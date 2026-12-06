"""Deterministic external benchmark judge — prevents LLMs from self-grading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape

from config import OUT_DIR

# Ground truth independiente (5 positivos + 5 negativos) verificado ópticamente en Sentinel-2 2024 vs 2026
# sobre el piloto ACP Panguana / Río Yuyapichis antes de ejecutar el detector SAR recalibrado.
DEFAULT_BENCHMARK_POINTS: list[dict[str, Any]] = [
    # 5 positivos: bosque cerrado en S2 2024 (BSI < -0.14) -> cicatriz minera/suelo desnudo en S2 2026 (BSI > +0.09)
    {"name": "yuyapichis_acp_panguana_front", "lat": -9.61035, "lon": -74.93484, "expected_alert": True},
    {"name": "yuyapichis_mid_meander_mining", "lat": -9.61472, "lon": -74.92430, "expected_alert": True},
    {"name": "yuyapichis_upper_tributary_1", "lat": -9.62435, "lon": -74.89765, "expected_alert": True},
    {"name": "yuyapichis_upper_tributary_2", "lat": -9.61671, "lon": -74.89458, "expected_alert": True},
    {"name": "quebrada_norte_yuyapichis_pit", "lat": -9.59193, "lon": -74.92520, "expected_alert": True},
    # 5 negativos: 2 bosque primario intacto (centroide oficial SERNANP parcela sur ACP Panguana + bloque NW), 2 barras del Pachitea, 1 desbroce pre-2024
    {"name": "panguana_primary_forest_south", "lat": -9.62631, "lon": -74.93075, "expected_alert": False},
    {"name": "nw_primary_forest_control", "lat": -9.58107, "lon": -74.97743, "expected_alert": False},
    {"name": "pachitea_sandbar_north", "lat": -9.60495, "lon": -74.96448, "expected_alert": False},
    {"name": "pachitea_sandbar_south", "lat": -9.64484, "lon": -74.97451, "expected_alert": False},
    {"name": "pre2024_yuyapichis_clearing", "lat": -9.62621, "lon": -74.97533, "expected_alert": False},
]


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math

    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _point_hits_feature(lat: float, lon: float, feat: dict[str, Any], buffer_m: float) -> bool:
    """Check if (lat, lon) lies within buffer_m of the feature geometry (or centroid fallback)."""
    geom_dict = feat.get("geometry")
    if geom_dict and geom_dict.get("type") in ("Polygon", "MultiPolygon"):
        poly = shape(geom_dict)
        # Approximate metric distance in degrees near equator (~111_320 m/deg)
        pt = Point(lon, lat)
        return (poly.distance(pt) * 111320.0) <= buffer_m
    p = feat.get("properties", {})
    if "lat" in p and "lon" in p:
        return _haversine_m(lat, lon, float(p["lat"]), float(p["lon"])) <= buffer_m
    return False


def evaluate_pilot(
    alerts_geojson: Path,
    benchmark_points: list[dict[str, Any]] | None = None,
    buffer_m: float = 150.0,
    min_recall: float = 0.85,
    max_fpr: float = 0.05,
    out_report: Path | None = None,
) -> dict[str, Any]:
    """
    Deterministic pass/fail gate:
    Checks whether alert geometries hit known positive mining sites and stay silent on intact/hard controls.
    """
    pts = benchmark_points or DEFAULT_BENCHMARK_POINTS
    data = json.loads(alerts_geojson.read_text(encoding="utf-8"))
    features = data.get("features", [])

    tp = fp = fn = tn = 0
    details = []
    for pt in pts:
        hit = any(_point_hits_feature(pt["lat"], pt["lon"], f, buffer_m) for f in features)
        exp = bool(pt["expected_alert"])
        if exp and hit:
            tp += 1
        elif exp and not hit:
            fn += 1
        elif not exp and hit:
            fp += 1
        else:
            tn += 1
        details.append({**pt, "detected": hit})

    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    passed = (recall >= min_recall) and (fpr <= max_fpr)

    report = {
        "passed_gate": passed,
        "recall": round(recall, 4),
        "false_positive_rate": round(fpr, 4),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "details": details,
        "next_action": "UNLOCK_FULL_BASINS" if passed else "RECALIBRATE_WITH_OPUS_5_5",
    }
    target = out_report or (OUT_DIR / "benchmark_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
