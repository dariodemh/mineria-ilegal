"""Automated pytest suite verifying SAR physics, CA-CFAR, Lee filter, checkpoints, and benchmark gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.arid_detector import detect_arid_window
from src.dossier_builder import build_github_pages_bundle
from src.eval_benchmark import evaluate_pilot
from src.gpu_detectors import cfar_dredge_detector, detect_window, lee_filter_array
from src.state import is_step_done, mark_step_done


def test_lee_filter_reduces_speckle_variance():
    rng = np.random.default_rng(42)
    # Uniform forest backscatter with multiplicative speckle
    clean = np.full((64, 64), 0.15, dtype=np.float32)
    noisy = clean * rng.gamma(shape=4.4, scale=1.0 / 4.4, size=(64, 64)).astype(np.float32)
    filtered = lee_filter_array(noisy, win=5)
    assert np.nanstd(filtered[5:-5, 5:-5]) < np.nanstd(noisy[5:-5, 5:-5])


def test_cfar_detects_synthetic_river_dredge_and_rejects_calm_water():
    rng = np.random.default_rng(7)
    # Calm river at -20 dB with slight noise
    vv_db = (-20.0 + rng.normal(0.0, 0.4, size=(64, 64))).astype(np.float32)
    water_mask = np.ones((64, 64), dtype=bool)
    # Inject a 2x2 metallic dredge at -6 dB in the center
    vv_db[31:33, 31:33] = -6.0

    det = cfar_dredge_detector(vv_db, water_mask)
    assert det[31, 31] and det[32, 32], "El detector CA-CFAR debe detectar la draga sintética"
    # Calm water far from target should have zero false alarms
    assert det[:15, :15].sum() == 0


def test_detect_window_requires_persistence_for_pits():
    # Forest baseline: VV ~ -8 dB (0.16), VH ~ -13 dB (0.05)
    base_vv = np.full((2, 48, 48), 0.16, dtype=np.float32)
    base_vh = np.full((2, 48, 48), 0.05, dtype=np.float32)

    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()

    # Persistent pit in center (drops ~6 dB in BOTH passes -> should trigger)
    curr_vh[:, 18:28, 18:28] = 0.012
    # Transient noise in corner (drops ONLY in pass 0 -> must NOT trigger persistent mask)
    curr_vh[0, 4:10, 4:10] = 0.010

    d_vh, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh)
    assert pit_mask[23, 23] == 1.0, "La poza persistente debe disparar alerta"
    assert pit_mask[6, 6] == 0.0, "Una caída en una sola pasada no debe disparar alerta persistente"
    assert d_vh[23, 23] < -3.0


def test_sandbar_inundation_rejected_and_forest_pit_detected():
    shape = (3, 64, 64)
    # Fondo de bosque: VV ~ -8 dB, VH ~ -13 dB
    base_vv = np.full(shape, 0.16, dtype=np.float32)
    base_vh = np.full(shape, 0.05, dtype=np.float32)
    # Barra de arena: VV ~ -15 dB, VH ~ -20 dB (0.01)
    base_vv[:, 8:20, 8:20] = 0.03
    base_vh[:, 8:20, 8:20] = 0.01

    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()
    # Inundación de la barra: -20 -> -26 dB en todas las pasadas
    curr_vh[:, 8:20, 8:20] = 0.0025
    # Poza en bosque: -13 -> -18 dB en todas las pasadas
    curr_vh[:, 40:52, 40:52] = 0.0158

    _, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh)
    assert pit_mask[14, 14] == 0.0, "Una barra de arena inundada no debe disparar poza"
    assert pit_mask[46, 46] == 1.0, "Una poza en bosque debe disparar alerta persistente"


def test_jrc_historical_river_mask_rejects_river_island_and_keeps_forest_pit():
    base_vv = np.full((3, 48, 48), 0.16, dtype=np.float32)
    base_vh = np.full((3, 48, 48), 0.05, dtype=np.float32)
    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()

    curr_vh[:, 5:15, 5:15] = 0.015
    curr_vh[:, 28:38, 28:38] = 0.015

    jrc_occ = np.zeros((48, 48), dtype=np.uint8)
    jrc_occ[5:15, 5:15] = 35
    jrc_ext = (jrc_occ > 0).astype(np.uint8)

    _, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh, jrc_occ=jrc_occ, jrc_ext=jrc_ext)
    assert pit_mask[10, 10] == 0.0, "Isla/barra fluvial histórica JRC no debe disparar poza"
    assert pit_mask[33, 33] == 1.0, "Poza en bosque de tierra firme debe mantenerse activa"


def test_worldcover_rejects_preexisting_cropland_and_urban():
    base_vv = np.full((3, 48, 48), 0.16, dtype=np.float32)
    base_vh = np.full((3, 48, 48), 0.05, dtype=np.float32)
    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()

    curr_vh[:, 5:15, 5:15] = 0.015    # pre-existing cropland (WorldCover=40)
    curr_vh[:, 28:38, 28:38] = 0.015  # primary forest (WorldCover=10)

    wc = np.full((48, 48), 10, dtype=np.uint8)
    wc[5:15, 5:15] = 40  # Cropland

    _, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh, worldcover=wc)
    assert pit_mask[10, 10] == 0.0, "Cultivo preexistente WorldCover=40 no debe disparar poza"
    assert pit_mask[33, 33] == 1.0, "Bosque WorldCover=10 sí debe disparar poza"


def test_arid_detector_catches_camp_and_tailings_rejects_snow_and_city():
    # Desert/puna baseline VV ~ -14 dB (0.04)
    base_vv = np.full((3, 64, 64), 0.04, dtype=np.float32)
    curr_vv = base_vv.copy()

    # 1. New metallic mining camp / plant (+5 dB jump: 0.04 -> 0.13)
    curr_vv[:, 10:20, 10:20] = 0.13
    # 2. Same jump inside pre-existing city (WorldCover=50 -> must be rejected)
    curr_vv[:, 45:55, 45:55] = 0.13

    s2_b_ndwi = np.full((64, 64), -0.15, dtype=np.float32)
    s2_c_ndwi = s2_b_ndwi.copy()
    # 3. New cyanidation / tailings pond (-0.15 -> +0.15)
    s2_c_ndwi[10:20, 40:50] = 0.15

    # 4. Snow / glacier mask (NDSI=0.6) in bottom-left -> must reject even if NDWI rises
    s2_c_ndsi = np.zeros((64, 64), dtype=np.float32)
    s2_c_ndsi[45:55, 10:20] = 0.60
    s2_c_ndwi[45:55, 10:20] = 0.20

    wc = np.full((64, 64), 60, dtype=np.uint8)  # Bare/sparse ground
    wc[45:55, 45:55] = 50  # Built-up city

    _, infra, pond = detect_arid_window(
        base_vv,
        curr_vv,
        s2_base_ndwi=s2_b_ndwi,
        s2_curr_ndwi=s2_c_ndwi,
        s2_curr_ndsi=s2_c_ndsi,
        worldcover=wc,
    )
    assert infra[15, 15] == 1.0, "Campamento/planta nueva en terreno árido debe detectarse"
    assert infra[50, 50] == 0.0, "Zona urbana preexistente WorldCover=50 debe rechazarse"
    assert pond[15, 45] == 1.0, "Nueva relavera/poza de cianuración debe detectarse"
    assert pond[50, 15] == 0.0, "Nieve/glaciar (NDSI alto) debe rechazarse"


def test_eval_benchmark_pass_and_fail(tmp_path: Path):
    gj = tmp_path / "pilot.geojson"
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "a1", "lat": -9.6195, "lon": -74.9410},
                "geometry": {"type": "Point", "coordinates": [-74.9410, -9.6195]},
            }
        ],
    }
    gj.write_text(json.dumps(fc), encoding="utf-8")
    synthetic_pts = [
        {"name": "pos1", "lat": -9.6195, "lon": -74.9410, "expected_alert": True},
        {"name": "neg1", "lat": -9.6137, "lon": -74.9356, "expected_alert": False},
    ]
    rep = evaluate_pilot(gj, benchmark_points=synthetic_pts, out_report=tmp_path / "bench.json")
    assert rep["passed_gate"] is True
    assert rep["recall"] == 1.0
    assert rep["false_positive_rate"] == 0.0


def test_state_checkpoint_and_dossier_merge(tmp_path: Path):
    st_file = tmp_path / "state.json"
    assert not is_step_done("pilot_panguana", "download_sar", state_path=st_file)
    mark_step_done("pilot_panguana", "download_sar", {"orbit": 76}, state_path=st_file)
    assert is_step_done("pilot_panguana", "download_sar", state_path=st_file)

    z1 = tmp_path / "alerts_pilot_panguana.geojson"
    z1.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "p1", "zone_id": "pilot_panguana", "area_ha": 1.2, "lat": -9.62, "lon": -74.94},
                        "geometry": {"type": "Point", "coordinates": [-74.94, -9.62]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out = build_github_pages_bundle(
        zone_geojsons=[z1],
        max_patches=0,
        out_dir=tmp_path / "out",
        docs_data_dir=tmp_path / "docs_data",
    )
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["metadata"]["total_alerts"] == 1


def test_dem_slope_rejects_steep_layover_in_both_biomes():
    # Amazonia: steep piedmont slope (35°) vs flat terrace (4°)
    base_vv = np.full((3, 48, 48), 0.16, dtype=np.float32)
    base_vh = np.full((3, 48, 48), 0.05, dtype=np.float32)
    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()
    curr_vh[:, 6:16, 6:16] = 0.015    # steep slope landslide / layover
    curr_vh[:, 28:38, 28:38] = 0.015  # flat alluvial terrace
    slope = np.full((48, 48), 4.0, dtype=np.float32)
    slope[6:16, 6:16] = 35.0
    _, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh, slope_deg=slope)
    assert pit_mask[11, 11] == 0.0, "Ladera escarpada (>24°) debe rechazarse en Amazonía"
    assert pit_mask[33, 33] == 1.0, "Terraza plana (4°) debe mantenerse activa"

    # Arid/Andean: steep canyon wall (38°) vs flat bench (8°)
    b_vv = np.full((3, 48, 48), 0.04, dtype=np.float32)
    c_vv = b_vv.copy()
    c_vv[:, 6:16, 6:16] = 0.14    # canyon layover
    c_vv[:, 28:38, 28:38] = 0.14  # flat camp/dump
    slope_a = np.full((48, 48), 8.0, dtype=np.float32)
    slope_a[6:16, 6:16] = 38.0
    _, infra, _ = detect_arid_window(b_vv, c_vv, slope_deg=slope_a)
    assert infra[11, 11] == 0.0, "Pared de cañón (>30°) debe rechazarse en motor Árido"
    assert infra[33, 33] == 1.0, "Plataforma en terreno moderado (8°) debe detectarse"


def test_amw_cnn_pytorch_forward_and_pre_triage_downgrade():
    from src.legal_overlay import _classify_pre_triage, _compute_confidence_score
    from src.mining_cnn import _prepare_bgrn_patch

    # Synthetic 4-band (R, G, B, NDWI) window must produce valid standardized (4, 44, 44) patch
    arr = np.zeros((4, 44, 44), dtype=np.float32)
    arr[0], arr[1], arr[2], arr[3] = 0.14, 0.16, 0.13, -0.35
    patch = _prepare_bgrn_patch(arr)
    assert patch is not None and patch.shape == (4, 44, 44) and np.isfinite(patch).all()

    # Dry inland clearing rejected by AMW CNN (prob=0.02) -> downgraded to agriculture/palm
    agro_rec = {
        "biome": "amazonia",
        "alert_type": "poza_o_tala_persistente",
        "legal_status": "FUERA_DE_CAPAS_LEGALES",
        "s2_valid_pct": 100.0,
        "s2_bsi": 0.01,
        "s2_ndti": 0.01,
        "rectangularity": 0.55,
        "dist_to_river_m": 1500.0,
        "delta_vh_db": -4.1,
        "cnn_mining_prob": 0.02,
        "slope_deg": 6.0,
    }
    assert _classify_pre_triage(agro_rec) == "PROBABLE_AGRICULTURA_O_PALMA"

    # Non-rectangular river-corridor scar confirmed by AMW CNN (prob=0.95) -> candidate + high confidence
    mine_rec = {**agro_rec, "s2_bsi": 0.07, "s2_ndti": 0.06, "dist_to_river_m": 120.0, "cnn_mining_prob": 0.95}
    cls = _classify_pre_triage(mine_rec)
    assert cls == "MINERIA_ALUVIAL_CANDIDATA"
    mine_rec["pre_triage_class"] = cls
    assert _compute_confidence_score(mine_rec) >= 80


def test_arid_detector_rejects_cropland_lomas_bloom_and_desert_dew():
    b_vv = np.full((3, 64, 64), 0.04, dtype=np.float32)
    c_vv = b_vv.copy()
    # Three +5 dB jumps (0.04 -> 0.13):
    # 1. Real mining camp (10:20, 10:20) — bare ground, optical RGB changes (+0.08)
    c_vv[:, 10:20, 10:20] = 0.13
    # 2. Coastal Lomas green bloom (10:20, 42:52) — NDVI jumps +0.25, BSI drops -0.15
    c_vv[:, 10:20, 42:52] = 0.13
    # 3. Untouched desert sand with garua dew (42:52, 10:20) — zero optical RGB/BSI change
    c_vv[:, 42:52, 10:20] = 0.13
    # 4. Irrigated cropland WorldCover=40 (42:52, 42:52)
    c_vv[:, 42:52, 42:52] = 0.13

    wc = np.full((64, 64), 60, dtype=np.uint8)
    wc[42:52, 42:52] = 40  # Cropland
    ndvi_b = np.full((64, 64), 0.04, dtype=np.float32)
    ndvi_c = ndvi_b.copy()
    ndvi_c[10:20, 42:52] = 0.30  # Lomas bloom
    bsi_b = np.full((64, 64), 0.14, dtype=np.float32)
    bsi_c = bsi_b.copy()
    bsi_c[10:20, 42:52] = -0.02
    rgb_diff = np.zeros((64, 64), dtype=np.float32)
    rgb_diff[10:20, 10:20] = 0.08  # real optical surface change at camp
    rgb_diff[10:20, 42:52] = 0.09
    rgb_diff[42:52, 42:52] = 0.08

    _, infra, _ = detect_arid_window(
        b_vv,
        c_vv,
        s2_base_bsi=bsi_b,
        s2_curr_bsi=bsi_c,
        worldcover=wc,
        s2_base_ndvi=ndvi_b,
        s2_curr_ndvi=ndvi_c,
        s2_abs_rgb_diff=rgb_diff,
    )
    assert infra[15, 15] == 1.0, "Campamento minero con cambio óptico debe detectarse"
    assert infra[15, 47] == 0.0, "Floración de lomas costeras debe rechazarse"
    assert infra[47, 15] == 0.0, "Rocío/garúa en arena sin cambio óptico debe rechazarse"
    assert infra[47, 47] == 0.0, "Cultivo WorldCover=40 en corredor árido debe rechazarse"


def test_fusion_classifier_and_quarterly_helper():
    from run_quarterly import quarter_to_date_range
    from src.fusion_classifier import predict_fusion_probs_from_features

    assert quarter_to_date_range("2026-Q3") == "2026-07-01/2026-09-30"
    assert quarter_to_date_range("2025-Q1") == "2025-01-01/2025-03-31"

    # Synthetic mining feature vector vs inland rectangular agriculture vector
    mine_x = np.array(
        [[-5.5, 0.09, 0.14, 0.07, 0.11, -0.05, 0.05, 0.02, 0.08, 0.05, 0.08, 0.25, 0.18, 0.42, 4.0, 4.0, 1.5, 0.99]],
        dtype=np.float32,
    )
    agro_x = np.array(
        [[-3.4, -0.06, -0.02, -0.01, 0.01, -0.45, -0.35, -0.25, -0.15, 0.35, 0.45, 0.13, 0.19, 0.82, 8.2, 6.0, 0.5, 0.02]],
        dtype=np.float32,
    )
    probs = predict_fusion_probs_from_features(np.vstack([mine_x, agro_x]))
    assert probs is not None and len(probs) == 2
    assert probs[0] > 0.70, f"Mina sintética debe puntuar alto, got {probs[0]}"
    assert probs[1] < 0.30, f"Chacra sintética debe puntuar bajo, got {probs[1]}"


def test_v22_tighter_slope_18_and_meander_40m_buffer(tmp_path: Path):
    from src.validation_summary import build_validation_summary, recalibrate_published_alerts

    # 1. Amazonia 19° steep piedmont slope must now be rejected (<18° cutoff in v2.2)
    base_vv = np.full((3, 64, 64), 0.16, dtype=np.float32)
    base_vh = np.full((3, 64, 64), 0.05, dtype=np.float32)
    curr_vv = base_vv.copy()
    curr_vh = base_vh.copy()
    curr_vh[:, 6:14, 6:14] = 0.014    # 19° piedmont slope -> rejected
    curr_vh[:, 6:14, 24:32] = 0.014   # 3 px (30 m) from JRC river -> rejected by 40 m meander buffer
    curr_vh[:, 44:54, 44:54] = 0.014  # flat inland pit -> kept

    slope = np.full((64, 64), 5.0, dtype=np.float32)
    slope[6:14, 6:14] = 19.0
    jrc_occ = np.zeros((64, 64), dtype=np.uint8)
    jrc_occ[6:14, 19:22] = 50  # river edge at col 21 -> cols 22..25 are within 40 m (4 px)

    _, pit_mask, _ = detect_window(base_vv, base_vh, curr_vv, curr_vh, jrc_occ=jrc_occ, slope_deg=slope)
    assert pit_mask[10, 10] == 0.0, "Ladera de 19° en selva alta debe rechazarse (corte v2.2 = 18°)"
    assert pit_mask[10, 24] == 0.0, "Margen a 30 m de cauce JRC debe rechazarse (buffer v2.2 = 40 m)"
    assert pit_mask[49, 49] == 1.0, "Poza plana tierra adentro debe detectarse"

    # 2. Recalibration + validation summary on synthetic GeoJSON
    gj = tmp_path / "alerts.geojson"
    fc = {
        "type": "FeatureCollection",
        "metadata": {"total_alerts": 3},
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": "steep_1",
                    "zone_id": "basin_camanti",
                    "biome": "amazonia",
                    "alert_type": "poza_o_tala_persistente",
                    "slope_deg": 20.5,
                    "dist_to_river_m": 500.0,
                    "area_ha": 0.5,
                    "lat": -13.1,
                    "lon": -70.8,
                },
                "geometry": {"type": "Point", "coordinates": [-70.8, -13.1]},
            },
            {
                "type": "Feature",
                "properties": {
                    "id": "meander_1",
                    "zone_id": "basin_lapampa",
                    "biome": "amazonia",
                    "alert_type": "poza_o_tala_persistente",
                    "slope_deg": 3.0,
                    "dist_to_river_m": 30.0,
                    "s2_bsi": 0.01,
                    "fusion_mining_prob": 0.2,
                    "pre_triage_class": "CAMBIO_COBERTURA_POR_VERIFICAR",
                    "area_ha": 0.4,
                    "lat": -12.9,
                    "lon": -70.0,
                },
                "geometry": {"type": "Point", "coordinates": [-70.0, -12.9]},
            },
            {
                "type": "Feature",
                "properties": {
                    "id": "mine_1",
                    "zone_id": "basin_lapampa",
                    "biome": "amazonia",
                    "alert_type": "poza_o_tala_persistente",
                    "slope_deg": 4.0,
                    "dist_to_river_m": 800.0,
                    "confidence_score": 85,
                    "pre_triage_class": "MINERIA_ALUVIAL_CANDIDATA",
                    "area_ha": 1.2,
                    "lat": -12.95,
                    "lon": -69.95,
                },
                "geometry": {"type": "Point", "coordinates": [-69.95, -12.95]},
            },
        ],
    }
    gj.write_text(json.dumps(fc), encoding="utf-8")
    rec = recalibrate_published_alerts(gj)
    assert rec["before_count"] == 3 and rec["after_count"] == 2
    assert rec["removed_steep_this_run"] == 1 and rec["retagged_meander_this_run"] == 1

    out_val = tmp_path / "validation_summary.json"
    val = build_validation_summary(gj, out_path=out_val)
    assert out_val.exists()
    assert val["total_alerts"] == 2
    assert val["physical_filters"]["slope_max_deg_amazonia"] == 18.0
    assert len(val["biome_profiles"]) == 4
