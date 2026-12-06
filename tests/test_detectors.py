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
