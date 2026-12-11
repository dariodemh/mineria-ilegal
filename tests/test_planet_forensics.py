"""Offline unit tests for Planet 3 m co-registered suite, Active Fronts Radar, 2-Agent Jury, and Feedback Loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.mining_fronts import _cluster_points_radius, classify_border_threat
from src.planet_analytic_8b import (
    bbox_area_km2,
    compute_8band_indices,
    detect_micro_dredges_and_plumes,
)
from src.planet_client import (
    CropResult,
    QuotaExceededError,
    QuotaGuard,
    lonlat_to_pixel,
    lonlat_to_tile_float,
    meters_per_pixel,
)
from src.planet_forensics import (
    auto_enhance_rgb,
    choose_window_width_m,
    compute_exg_inside_polygon,
    estimate_onset_month,
    select_priority_alerts,
)
from src.planet_jury_and_feedback import compute_feedback_report, reconcile_jury_votes


def test_gitignore_and_license_protect_planet_data_from_mit() -> None:
    gi = Path(".gitignore").read_text(encoding="utf-8")
    assert "data/planet/" in gi
    assert "outputs/planet_audit/" in gi
    assert ".env" in gi
    lic = Path("LICENSE").read_text(encoding="utf-8")
    assert "Planet Labs PBC" in lic
    assert "excluded from the MIT License" in lic


def test_tile_math_and_crop_projection() -> None:
    lon, lat = -74.935, -9.615
    tx, ty = lonlat_to_tile_float(lon, lat, 16)
    assert 0 < tx < (1 << 16)
    assert 0 < ty < (1 << 16)
    gsd = meters_per_pixel(lat, 16)
    assert 2.0 < gsd < 2.6

    gx, gy = lonlat_to_pixel(lon, lat, 16)
    crop = CropResult(
        image=np.zeros((256, 256, 3), dtype=np.uint8),
        zoom=16,
        origin_px_x=gx - 128.0,
        origin_px_y=gy - 128.0,
        tiles_used=1,
        tiles_from_cache=0,
        valid_fraction=1.0,
    )
    lx, ly = crop.lonlat_to_local_px(lon, lat)
    assert abs(lx - 128.0) < 1e-6
    assert abs(ly - 128.0) < 1e-6


def test_quota_guard_blocks_before_exceeding_limit(tmp_path: Path) -> None:
    qg = QuotaGuard(max_basemap_tiles=2, max_scene_tiles=1, ledger_path=tmp_path / "ledger.json")
    qg.check_and_record_tile("basemap")
    qg.check_and_record_tile("basemap")
    with pytest.raises(QuotaExceededError):
        qg.check_and_record_tile("basemap")

    qg.check_and_record_tile("scene")
    with pytest.raises(QuotaExceededError):
        qg.check_and_record_tile("scene")

    qg.record_cache_hit()
    qg.save()
    saved = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert saved["total_basemap_tiles"] == 2
    assert saved["total_scene_tiles"] == 1
    assert saved["total_cache_hits"] == 1


def test_adaptive_zoom_and_dark_scene_auto_enhance() -> None:
    assert choose_window_width_m(0.07, 25.0, "posible_draga_cfar") == 240.0
    assert choose_window_width_m(0.85, 100.0, "poza_o_tala_persistente") == 360.0
    assert choose_window_width_m(5.0, 300.0, "poza_o_tala_persistente") == 720.0

    # Dark shadowed Amazon river image gets lifted cleanly
    dark = np.full((64, 64, 3), (12, 24, 14), dtype=np.uint8)
    dark[20:40, 20:40] = (30, 50, 32)
    lifted = auto_enhance_rgb(dark)
    assert float(lifted.mean()) > float(dark.mean()) + 30.0

    # Bright desert image is left untouched
    desert = np.full((64, 64, 3), (185, 165, 135), dtype=np.uint8)
    np.testing.assert_array_equal(auto_enhance_rgb(desert), desert)


def test_persistent_onset_ignores_transient_cloud_spike() -> None:
    months = ["2024-08", "2025-02", "2025-08", "2026-02", "2026-07", "2026-11"]
    # Real persistent clearing in 2026-02
    exg_real = [0.18, 0.17, 0.16, 0.02, -0.01, -0.02]
    onset, drop = estimate_onset_month(months, exg_real)
    assert onset == "2026-02"
    assert drop >= 0.14

    # Single-month cloud spike in 2026-02 (recovers back to forest in 2026-07 & 2026-11) -> must be None!
    exg_cloud_spike = [0.18, 0.17, 0.18, 0.00, 0.17, 0.18]
    onset_cloud, _ = estimate_onset_month(months, exg_cloud_spike, cloud_flags=[False, False, False, True, False, False])
    assert onset_cloud is None


def test_exg_inside_polygon_distinguishes_forest_from_bare_soil() -> None:
    lon, lat = -74.935, -9.615
    gx, gy = lonlat_to_pixel(lon, lat, 15)
    geom = {
        "type": "Polygon",
        "coordinates": [
            [
                [lon - 0.001, lat - 0.001],
                [lon + 0.001, lat - 0.001],
                [lon + 0.001, lat + 0.001],
                [lon - 0.001, lat + 0.001],
                [lon - 0.001, lat - 0.001],
            ]
        ],
    }
    forest = np.full((256, 256, 3), (35, 110, 40), dtype=np.uint8)
    bare = np.full((256, 256, 3), (175, 145, 110), dtype=np.uint8)
    c_forest = CropResult(forest, 15, gx - 128, gy - 128, 1, 0, 1.0)
    c_bare = CropResult(bare, 15, gx - 128, gy - 128, 1, 0, 1.0)
    assert compute_exg_inside_polygon(c_forest, geom) > 0.45
    assert compute_exg_inside_polygon(c_bare, geom) < 0.05


def test_8band_micro_dredge_and_turbidity_synthetic() -> None:
    sr = np.zeros((8, 64, 64), dtype=np.uint16)
    sr[0], sr[1], sr[2], sr[3], sr[4], sr[5], sr[6], sr[7] = 700, 800, 950, 1100, 1350, 1300, 700, 450
    sr[:, 30:33, 30:33] = 3600
    sr[7, 30:33, 30:33] = 3500

    idx = compute_8band_indices(sr)
    assert float(np.median(idx["turbidity"])) > 0.12
    out = detect_micro_dredges_and_plumes(sr)
    assert out["dredge_count"] == 1
    assert out["plume_area_ha"] > 0.3


def test_mining_fronts_clustering_and_border_threat() -> None:
    xs = np.array([0.0, 500.0, 900.0, 5000.0, 5300.0])
    ys = np.array([0.0, 200.0, 100.0, 5000.0, 5200.0])
    clusters = _cluster_points_radius(xs, ys, radius_m=1200.0)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [2, 3]
    assert classify_border_threat(0.0) == "INVASION_ACTIVA"
    assert classify_border_threat(320.0) == "AMENAZA_INMINENTE"
    assert classify_border_threat(1400.0) == "APROXIMACION"
    assert classify_border_threat(4500.0) == "ZONA_EXTERNA"


def test_two_agent_jury_and_feedback_loop() -> None:
    assert reconcile_jury_votes("CONFIRMAR", "CONFIRMAR") == "CONFIRMADO_CONSENSO"
    assert reconcile_jury_votes("DESCARTAR", "DESCARTAR") == "FALSO_POSITIVO_CONSENSO"
    assert reconcile_jury_votes("CONFIRMAR", "DESCARTAR") == "REVISION_HUMANA"

    fb = compute_feedback_report(
        {
            "verdicts": [
                {"alert_id": "a1", "zone_id": "basin_huanuco", "alert_type": "poza_o_tala_persistente", "verdict": "CONFIRMADO_MINERIA"},
                {"alert_id": "a2", "zone_id": "basin_camanti", "alert_type": "poza_o_tala_persistente", "verdict": "FALSO_POSITIVO"},
                {"alert_id": "a3", "zone_id": "basin_camanti", "alert_type": "poza_o_tala_persistente", "verdict": "FALSO_POSITIVO"},
            ]
        }
    )
    assert fb["true_positives_3m"] == 1
    assert fb["false_positives_3m"] == 2
    assert any("basin_camanti" in rec for rec in fb["calibration_recommendations"])


def test_priority_selector_and_bbox_area(tmp_path: Path) -> None:
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": "anp_1",
                    "zone_id": "basin_nanay",
                    "alert_type": "poza_o_tala_persistente",
                    "area_ha": 4.5,
                    "legal_status": "sernanp_anp_nacional_definitiva",
                    "novelty_status": "POSIBLE_FOCO_NUEVO_2026",
                },
                "geometry": {"type": "Point", "coordinates": [-73.8, -3.8]},
            },
            {
                "type": "Feature",
                "properties": {
                    "id": "drg_1",
                    "zone_id": "basin_santiago",
                    "alert_type": "posible_draga_cfar",
                    "area_ha": 0.2,
                    "legal_status": "sernanp_comunidades_nativas",
                    "novelty_status": "POSIBLE_FOCO_NUEVO_2026",
                    "near_port": False,
                },
                "geometry": {"type": "Point", "coordinates": [-77.8, -4.4]},
            },
        ],
    }
    p = tmp_path / "alerts.geojson"
    p.write_text(json.dumps(gj), encoding="utf-8")
    sel = select_priority_alerts(p, mode="pilot", limit=10)
    ids = [f["properties"]["id"] for _, f in sel]
    assert set(ids) == {"anp_1", "drg_1"}
    assert 100.0 < bbox_area_km2((-75.0, -9.7, -74.9, -9.6)) < 130.0
