"""
Planet 3 m Forensic Judge, Monthly Archaeology Timeline (2016-2026) & Interactive Slider Studio.

Key upgrades for visual & scientific fidelity:
- EXACT pixel-for-pixel co-registration across Sentinel-1/2 (10 m), Planet Base 2024,
  Planet 3 m 2026 (SuperDove PSB.SD), and all 6 monthly timeline frames (same center & same meters).
- Adaptive close-up zoom (~240 m for dredges/micro-pits, ~380 m medium, ~560 m+ large).
- Smart percentile auto-contrast for shadowed Amazon rivers/forests + local cloud rejection.
- Persistent ExG onset detection (ignores transient single-month cloud frames).
- Interactive Before/After (2024 <-> 2026) Curtain Slider + Sentinel SAR overlay toggle in HTML.

LICENSE & PRIVACY:
- Source code is MIT. All Planet imagery/tiles/HTML reports live strictly inside gitignored
  `outputs/planet_audit/` and are excluded from MIT (`© Planet Labs PBC — Education & Research`).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
from shapely.geometry import shape

from config import DOCS_DATA_DIR, PROC_DIR
from src.planet_client import (
    PLANET_AUDIT_DIR,
    CropResult,
    PlanetClient,
    QuotaExceededError,
    QuotaGuard,
    meters_per_pixel,
)

CARDS_DIR = PLANET_AUDIT_DIR / "cards"
FRAMES_DIR = PLANET_AUDIT_DIR / "frames"
TIMELINE_DEFAULT_MONTHS = (
    "2024_08",
    "2025_02",
    "2025_08",
    "2026_02",
    "2026_07",
    "2026_11",
)
ATTRIBUTION_TEXT = "Planet Labs PBC | Education & Research (Non-Commercial, excl. MIT)"


@dataclass
class AlertAuditRecord:
    alert_id: str
    zone_id: str
    zone_name: str
    biome: str
    alert_type: str
    priority_bucket: str
    lon: float
    lat: float
    area_ha: float
    window_width_m: float
    legal_status: str
    novelty_status: str
    catastro_estado: str
    reinfo_nearby: Any
    delta_vh_db: Any
    s2_bsi: Any
    s2_ndti: Any
    card_rel: str | None = None
    frame_before_rel: str | None = None
    frame_after_rel: str | None = None
    frame_sar_rel: str | None = None
    scene_2026_id: str | None = None
    scene_2026_date: str | None = None
    scene_2026_cloud: float | None = None
    scene_2026_inst: str | None = None
    scene_2024_date: str | None = None
    timeline_months: list[str] = field(default_factory=list)
    timeline_exg: list[float] = field(default_factory=list)
    estimated_onset_month: str | None = None
    exg_drop_max: float = 0.0
    tiles_spent_basemap: int = 0
    tiles_spent_scene: int = 0
    jury_verdict: str | None = None
    jury_prosecutor: str | None = None
    jury_skeptic: str | None = None
    front_id: str | None = None
    border_threat: str | None = None
    nearest_protected_str: str | None = None


def _ascii(text: str) -> str:
    """Normalize Spanish accents/dashes cleanly for OpenCV bitmap font."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return s.replace("  ", " ").strip()


def _feature_centroid_and_span_m(feat: dict[str, Any]) -> tuple[float, float, float]:
    geom = shape(feat["geometry"])
    pt = geom.representative_point()
    lon, lat = float(pt.x), float(pt.y)
    minx, miny, maxx, maxy = geom.bounds
    dx_m = (maxx - minx) * 111320.0 * math.cos(math.radians(lat))
    dy_m = (maxy - miny) * 111320.0
    return lon, lat, max(dx_m, dy_m, 20.0)


def choose_window_width_m(area_ha: float, span_m: float, alert_type: str = "") -> float:
    """Adaptive close-up ground width (meters) so 2024 vs 2026 differences jump out to the human eye."""
    if alert_type == "posible_draga_cfar" or area_ha < 0.30:
        base = 240.0
    elif area_ha < 1.80:
        base = 360.0
    else:
        base = 520.0
    return float(min(900.0, max(base, span_m * 2.4)))


def _crop_cloud_fraction(rgb: np.ndarray) -> float:
    """Estimate bright white cloud/haze fraction directly inside the alert crop."""
    if rgb.size == 0:
        return 1.0
    r, g, b = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    bright = np.minimum(np.minimum(r, g), b) > 198.0
    sat = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 38.0
    return float(np.mean(bright & sat))


def auto_enhance_rgb(rgb: np.ndarray) -> np.ndarray:
    """
    Gentle luminance-aware contrast lift for dark tropical scenes (e.g. shadowed rivers/canopy)
    without washing out bright deserts or clouds.
    """
    if rgb.size == 0:
        return rgb
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    valid = gray > 3.0
    if not np.any(valid):
        return rgb
    p50 = float(np.percentile(gray[valid], 50))
    if p50 >= 78.0:
        return rgb  # Already well-exposed (desert, bright clearings)

    # Preserve natural RGB chromaticity while lifting shadowed tropical rivers & canopy
    scale = min(2.4, 92.0 / max(p50, 18.0))
    out = np.clip((rgb.astype(np.float32) / 255.0) * scale, 0.0, 1.0)
    gamma = 0.78 if p50 < 45.0 else 0.88
    out = np.power(out, gamma) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def select_priority_alerts(
    geojson_path: Path,
    mode: str = "pilot",
    limit: int = 30,
    zone_filter: str | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Select highest-value alerts for 3 m verification."""
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    feats = data.get("features", [])
    if zone_filter:
        feats = [f for f in feats if f.get("properties", {}).get("zone_id") == zone_filter]

    def _area(f: dict[str, Any]) -> float:
        return float(f.get("properties", {}).get("area_ha") or 0.0)

    def _legal(f: dict[str, Any]) -> str:
        return str(f.get("properties", {}).get("legal_status") or "").lower()

    dragas = sorted(
        [f for f in feats if f.get("properties", {}).get("alert_type") == "posible_draga_cfar"],
        key=lambda f: (0 if f.get("properties", {}).get("near_port") else 1, _area(f)),
        reverse=True,
    )
    anp_new = sorted(
        [
            f
            for f in feats
            if "sernanp_anp_nacional_definitiva" in _legal(f)
            and f.get("properties", {}).get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026"
        ],
        key=_area,
        reverse=True,
    )
    anp_all = sorted(
        [f for f in feats if "sernanp_anp_nacional_definitiva" in _legal(f)],
        key=lambda f: (1 if f.get("properties", {}).get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026" else 0, _area(f)),
        reverse=True,
    )
    qhapaq = sorted(
        [f for f in feats if "qhapaq" in _legal(f) or "sigda" in _legal(f)],
        key=lambda f: (1 if "qhapaq" in _legal(f) else 0, _area(f)),
        reverse=True,
    )

    picked: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()

    def _add(bucket: str, items: list[dict[str, Any]], cap: int) -> None:
        count = 0
        for f in items:
            aid = str(f.get("properties", {}).get("id", ""))
            if not aid or aid in seen:
                continue
            seen.add(aid)
            picked.append((bucket, f))
            count += 1
            if count >= cap or len(picked) >= limit:
                break

    if mode == "pilot":
        _add("QHAPAQ_NAN", [f for f in qhapaq if "qhapaq" in _legal(f)], min(3, limit))
        _add("DRAGA_CFAR", _round_robin_by_zone(dragas), min(12, limit))
        _add("ANP_NUEVO_2026", _round_robin_by_zone(anp_new), max(0, limit - len(picked)))
        if len(picked) < limit:
            _add("ANP_NACIONAL", _round_robin_by_zone(anp_all), limit - len(picked))
    elif mode == "anp":
        _add("ANP_NACIONAL", _round_robin_by_zone(anp_all), limit)
    elif mode == "dragas":
        _add("DRAGA_CFAR", _round_robin_by_zone(dragas), limit)
    elif mode == "qhapaq":
        _add("PATRIMONIO", _round_robin_by_zone(qhapaq), limit)
    elif mode == "new2026":
        new26 = sorted(
            [f for f in feats if f.get("properties", {}).get("novelty_status") == "POSIBLE_FOCO_NUEVO_2026"],
            key=_area,
            reverse=True,
        )
        _add("FOCO_NUEVO_2026", _round_robin_by_zone(new26), limit)
    else:
        raise ValueError(f"Unknown selection mode: {mode}")

    return picked[:limit]


def _round_robin_by_zone(feats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_zone: dict[str, list[dict[str, Any]]] = {}
    for f in feats:
        zid = str(f.get("properties", {}).get("zone_id", "unknown"))
        by_zone.setdefault(zid, []).append(f)
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for zid in sorted(by_zone.keys()):
            bucket = by_zone[zid]
            if idx < len(bucket):
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _extract_rings(geom_dict: dict[str, Any]) -> list[list[tuple[float, float]]]:
    gtype = geom_dict.get("type")
    coords = geom_dict.get("coordinates", [])
    rings: list[list[tuple[float, float]]] = []
    if gtype == "Polygon" and coords:
        rings.append([(float(x), float(y)) for x, y in coords[0]])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                rings.append([(float(x), float(y)) for x, y in poly[0]])
    return rings


def _rasterize_geom_on_crop(crop: CropResult, geom_dict: dict[str, Any], h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for ring in _extract_rings(geom_dict):
        pts = np.array([crop.lonlat_to_local_px(lon, lat) for lon, lat in ring], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    return mask


def compute_exg_inside_polygon(crop: CropResult, geom_dict: dict[str, Any]) -> float:
    """Compute Excess Green index `ExG = (2G - R - B) / 255` inside the alert polygon."""
    h, w = crop.image.shape[:2]
    mask = _rasterize_geom_on_crop(crop, geom_dict, h, w)
    if mask.sum() < 4:
        cx, cy = w // 2, h // 2
        mask[max(0, cy - 10) : min(h, cy + 10), max(0, cx - 10) : min(w, cx + 10)] = 1
    rgb = crop.image.astype(np.float32) / 255.0
    exg = 2.0 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]
    vals = exg[mask > 0]
    return float(np.median(vals)) if vals.size > 0 else 0.0


def estimate_onset_month(
    months: list[str],
    exg_series: list[float],
    cloud_flags: list[bool] | None = None,
    drop_threshold: float = 0.045,
) -> tuple[str | None, float]:
    """
    Detect earliest PERSISTENT vegetation/ExG loss, ignoring transient cloudy frames.
    Requires the final clear frame to remain below the initial clear baseline by >= drop_threshold.
    """
    if len(months) < 2 or len(months) != len(exg_series):
        return None, 0.0
    flags = cloud_flags if cloud_flags and len(cloud_flags) == len(months) else [False] * len(months)
    clean = [(m, float(v)) for m, v, c in zip(months, exg_series, flags) if not c]
    if len(clean) < 2:
        return None, 0.0

    baseline = clean[0][1]
    final_val = clean[-1][1]
    persistent_drop = baseline - final_val
    if persistent_drop < drop_threshold:
        return None, round(max(0.0, persistent_drop), 4)

    # Find sharpest permanent step drop where vegetation stays down afterwards
    best_month = clean[-1][0]
    best_drop = 0.0
    for i in range(1, len(clean)):
        step_drop = clean[i - 1][1] - clean[i][1]
        stays_down = max(v for _, v in clean[i:]) <= baseline - drop_threshold * 0.5
        if step_drop > best_drop and stays_down:
            best_drop = step_drop
            best_month = clean[i][0]
    return best_month, round(max(persistent_drop, best_drop), 4)


def _draw_scale_bar(panel: np.ndarray, width_m: float) -> None:
    """Draw a crisp ground scale bar (50 m or 100 m) in the bottom-left corner."""
    h, w = panel.shape[:2]
    bar_m = 50 if width_m <= 280 else (100 if width_m <= 600 else 200)
    bar_px = max(18, int(round((bar_m / width_m) * w)))
    x0, y0 = 10, h - 12
    cv2.rectangle(panel, (x0 - 3, y0 - 15), (x0 + bar_px + 38, y0 + 5), (12, 16, 22), -1)
    cv2.line(panel, (x0, y0), (x0 + bar_px, y0), (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(panel, f"{bar_m}m", (x0 + bar_px + 4, y0 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (240, 244, 248), 1, cv2.LINE_AA)


def _draw_overlay(
    crop: CropResult,
    geom_dict: dict[str, Any],
    lon: float,
    lat: float,
    label: str,
    width_m: float,
    out_size: int = 320,
    contour_bgr: tuple[int, int, int] = (0, 235, 255),
    enhance: bool = True,
    show_scale: bool = True,
    draw_label: bool = True,
) -> np.ndarray:
    """Render a co-registered BGR panel from CropResult with exact polygon overlay & scale bar."""
    rgb = auto_enhance_rgb(crop.image) if enhance else crop.image
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    scale_x = out_size / float(w)
    scale_y = out_size / float(h)
    panel = cv2.resize(bgr, (out_size, out_size), interpolation=cv2.INTER_CUBIC)

    drew_poly = False
    for ring in _extract_rings(geom_dict):
        pts = np.array(
            [
                (
                    int(round(crop.lonlat_to_local_px(x, y)[0] * scale_x)),
                    int(round(crop.lonlat_to_local_px(x, y)[1] * scale_y)),
                )
                for x, y in ring
            ],
            dtype=np.int32,
        )
        if len(pts) >= 3:
            cv2.polylines(panel, [pts], isClosed=True, color=(0, 0, 0), thickness=3, lineType=cv2.LINE_AA)
            cv2.polylines(panel, [pts], isClosed=True, color=contour_bgr, thickness=1, lineType=cv2.LINE_AA)
            drew_poly = True

    if not drew_poly:
        cx, cy = crop.lonlat_to_local_px(lon, lat)
        px, py = int(round(cx * scale_x)), int(round(cy * scale_y))
        cv2.circle(panel, (px, py), 10, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(panel, (px, py), 10, contour_bgr, 1, cv2.LINE_AA)

    if show_scale:
        _draw_scale_bar(panel, width_m)
    if draw_label:
        cv2.rectangle(panel, (0, 0), (out_size, 22), (14, 18, 26), -1)
        cv2.putText(panel, _ascii(label), (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
    return panel


def render_coregistered_sentinel_panel(
    zone_id: str,
    alert_type: str,
    geom_dict: dict[str, Any],
    lon: float,
    lat: float,
    width_m: float,
    out_size: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice Sentinel-1 SAR (ΔVH / ΔVV+ / CFAR) directly from `data/processed/{zone_id}_sar_alerts.tif`
    at the EXACT same `(lon, lat, width_m)` box as Planet 2024 & Planet 2026!
    Returns (labeled_panel_bgr, clean_sar_bgr_for_slider_overlay).
    """
    sar_path = PROC_DIR / f"{zone_id}_sar_alerts.tif"
    is_arid = zone_id.startswith("arid_")
    if not sar_path.exists():
        blank = np.full((out_size, out_size, 3), 24, dtype=np.uint8)
        cv2.putText(blank, "SAR raster no cacheado", (40, out_size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        return blank, blank.copy()

    with rasterio.open(sar_path) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        ux, uy = tr.transform(lon, lat)
        px_m = abs(float(src.transform.a)) or 10.0
        half_px = max(6.0, (width_m / 2.0) / px_m)
        py, px = src.index(ux, uy)
        col_off = px - half_px
        row_off = py - half_px
        win_sz = half_px * 2.0
        win = Window(col_off, row_off, win_sz, win_sz)
        band1 = src.read(1, window=win, boundless=True, fill_value=np.nan)
        band3 = src.read(3, window=win, boundless=True, fill_value=0.0) if src.count >= 3 else np.zeros_like(band1)

        if alert_type == "posible_draga_cfar" and np.any(band3 >= 1.0):
            norm = np.clip(band3 * 120.0, 0, 255).astype(np.uint8)
            cmap = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
            title = "Sentinel-1 CFAR Draga (10m)"
        else:
            norm = np.clip((np.nan_to_num(band1, nan=0.0) + 6.0) / 12.0 * 255.0, 0, 255).astype(np.uint8)
            cmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            title = "Sentinel-1 SAR dVV+ (10m)" if is_arid else "Sentinel-1 SAR dVH (10m)"

        clean = cv2.resize(cmap, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
        panel = clean.copy()

        # Project exact alert polygon onto Sentinel window
        for ring in _extract_rings(geom_dict):
            pts = []
            for rx, ry in ring:
                rux, ruy = tr.transform(rx, ry)
                rrow, rcol = src.index(rux, ruy)
                lx = (rcol - col_off) / win_sz * out_size
                ly = (rrow - row_off) / win_sz * out_size
                pts.append((int(round(lx)), int(round(ly))))
            if len(pts) >= 3:
                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(panel, [arr], True, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.polylines(panel, [arr], True, (0, 255, 255), 1, cv2.LINE_AA)

        _draw_scale_bar(panel, width_m)
        cv2.rectangle(panel, (0, 0), (out_size, 22), (14, 18, 26), -1)
        cv2.putText(panel, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (147, 197, 253), 1, cv2.LINE_AA)
        return panel, clean


def render_forensic_card(
    alert_id: str,
    sentinel_panel: np.ndarray,
    before_panel: np.ndarray,
    after_panel: np.ndarray,
    timeline_panels: list[np.ndarray],
    header_text: str,
    out_path: Path,
) -> None:
    """Compose aligned forensic inspection card: Top (SAR 10m | Planet 2024 | Planet 3m 2026) + Bottom Timeline."""
    top_row = np.hstack([sentinel_panel, before_panel, after_panel])  # 320 x 960
    total_w = top_row.shape[1]

    if timeline_panels:
        n_tl = len(timeline_panels)
        tile_w = total_w // n_tl
        tl_resized = [cv2.resize(p, (tile_w, tile_w), interpolation=cv2.INTER_AREA) for p in timeline_panels]
        tl_row = np.hstack(tl_resized)
        if tl_row.shape[1] < total_w:
            pad = np.full((tl_row.shape[0], total_w - tl_row.shape[1], 3), 16, dtype=np.uint8)
            tl_row = np.hstack([tl_row, pad])
    else:
        tl_row = np.full((8, total_w, 3), 16, dtype=np.uint8)

    header = np.full((30, total_w, 3), 12, dtype=np.uint8)
    cv2.putText(header, _ascii(header_text)[:118], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (248, 250, 252), 1, cv2.LINE_AA)

    footer = np.full((22, total_w, 3), 12, dtype=np.uint8)
    cv2.putText(footer, _ascii(f"{alert_id}  |  {ATTRIBUTION_TEXT}"), (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1, cv2.LINE_AA)

    card = np.vstack([header, top_row, tl_row, footer])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), card)


def _find_clean_scene_crop(
    client: PlanetClient,
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
    crop_px: int,
    zoom: int = 16,
    max_cloud: float = 0.15,
) -> tuple[dict[str, Any] | None, CropResult | None]:
    """Search permitted PSScenes and pick the cleanest one whose LOCAL crop has low cloud cover."""
    scenes = client.search_best_scenes(lon, lat, start_date, end_date, max_cloud=max_cloud, limit=10)
    if not scenes and max_cloud < 0.35:
        scenes = client.search_best_scenes(lon, lat, start_date, end_date, max_cloud=0.35, limit=8)

    best_fallback: tuple[dict[str, Any], CropResult, float] | None = None
    for sc in scenes[:5]:
        try:
            crop = client.fetch_centered_crop("scene", sc["id"], lon, lat, z=zoom, crop_px=crop_px)
        except Exception:
            continue
        if crop.valid_fraction < 0.65:
            continue
        cfrac = _crop_cloud_fraction(crop.image)
        if cfrac <= 0.25:
            return sc, crop
        if best_fallback is None or cfrac < best_fallback[2]:
            best_fallback = (sc, crop, cfrac)

    if best_fallback is not None:
        return best_fallback[0], best_fallback[1]
    return None, None


def run_pilot_forensics(
    geojson_path: Path = DOCS_DATA_DIR / "alerts_forensic.geojson",
    mode: str = "pilot",
    limit: int = 30,
    zone_filter: str | None = None,
    max_basemap_tiles: int = 350,
    max_scene_tiles: int = 260,
    include_timeline: bool = True,
    output_name: str = "pilot",
    fronts_lookup: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, list[AlertAuditRecord]]:
    """Execute aligned 3 m verification + monthly archaeology + interactive HTML Slider Studio."""
    quota = QuotaGuard(max_basemap_tiles=max_basemap_tiles, max_scene_tiles=max_scene_tiles)
    client = PlanetClient(quota=quota)

    available_mosaics = set(client.list_monthly_mosaics(years=(2024, 2025, 2026)))
    timeline_mosaics = [
        f"global_monthly_{ym}_mosaic"
        for ym in TIMELINE_DEFAULT_MONTHS
        if f"global_monthly_{ym}_mosaic" in available_mosaics
    ]
    if not timeline_mosaics and available_mosaics:
        sorted_m = sorted(available_mosaics)
        idxs = np.linspace(0, len(sorted_m) - 1, min(6, len(sorted_m)), dtype=int)
        timeline_mosaics = [sorted_m[i] for i in idxs]

    selected = select_priority_alerts(geojson_path, mode=mode, limit=limit, zone_filter=zone_filter)
    print(f"[planet_forensics] Selected {len(selected)} alerts (mode={mode}). Aligned close-up mode ON.")

    records: list[AlertAuditRecord] = []
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    for idx, (bucket, feat) in enumerate(selected, start=1):
        p = feat.get("properties", {})
        aid = str(p.get("id", f"alert_{idx}"))
        lon, lat, span_m = _feature_centroid_and_span_m(feat)
        area_ha = float(p.get("area_ha") or 0.0)
        atype = str(p.get("alert_type", ""))
        width_m = choose_window_width_m(area_ha, span_m, atype)
        crop_px_z16 = max(84, min(384, int(round(width_m / meters_per_pixel(lat, 16)))))
        crop_px_z15 = max(44, min(256, int(round(width_m / meters_per_pixel(lat, 15)))))

        bm_before = quota.session_basemap_tiles
        sc_before = quota.session_scene_tiles
        front_meta = (fronts_lookup or {}).get(aid, {})

        rec = AlertAuditRecord(
            alert_id=aid,
            zone_id=str(p.get("zone_id", "")),
            zone_name=str(p.get("zone_name", "")),
            biome=str(p.get("biome", "")),
            alert_type=atype,
            priority_bucket=bucket,
            lon=round(lon, 6),
            lat=round(lat, 6),
            area_ha=area_ha,
            window_width_m=round(width_m, 1),
            legal_status=str(p.get("legal_status", "")),
            novelty_status=str(p.get("novelty_status", "")),
            catastro_estado=str(p.get("catastro_estado", "")),
            reinfo_nearby=p.get("reinfo_nearby"),
            delta_vh_db=p.get("delta_vh_db"),
            s2_bsi=p.get("s2_bsi"),
            s2_ndti=p.get("s2_ndti"),
            front_id=front_meta.get("front_id"),
            border_threat=front_meta.get("border_threat"),
            nearest_protected_str=front_meta.get("nearest_protected_str"),
        )

        try:
            # 1. Sentinel-1 SAR panel at EXACT same (lon, lat, width_m)
            sar_panel, sar_clean = render_coregistered_sentinel_panel(
                rec.zone_id, atype, feat["geometry"], lon, lat, width_m, out_size=320
            )

            # 2. Planet 2024 Baseline CENTERED at exact same width_m (z=15)
            base_m = timeline_mosaics[0] if timeline_mosaics else "global_monthly_2024_08_mosaic"
            crop24 = client.fetch_centered_crop("basemap", base_m, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
            rec.scene_2024_date = base_m[15:22].replace("_", "-")
            before_panel = _draw_overlay(
                crop24, feat["geometry"], lon, lat, f"Planet Base {rec.scene_2024_date}", width_m, out_size=320, contour_bgr=(120, 255, 160)
            )
            before_clean = _draw_overlay(
                crop24, feat["geometry"], lon, lat, "", width_m, out_size=320, contour_bgr=(120, 255, 160), draw_label=False
            )

            # 3. Planet 3 m 2026 SuperDove CENTERED at exact same width_m (z=16) with local cloud rejection
            sc26, crop26 = _find_clean_scene_crop(client, lon, lat, "2026-05-01", "2026-12-31", crop_px=crop_px_z16, zoom=16)
            if sc26 and crop26:
                rec.scene_2026_id = sc26["id"]
                rec.scene_2026_date = sc26["date"]
                rec.scene_2026_cloud = sc26["cloud_cover"]
                rec.scene_2026_inst = sc26["instrument"]
                after_label = f"Planet 3m {sc26['date']} ({sc26['instrument']})"
            else:
                latest_m = timeline_mosaics[-1]
                crop26 = client.fetch_centered_crop("basemap", latest_m, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
                rec.scene_2026_date = latest_m[15:22].replace("_", "-")
                after_label = f"Planet Basemap {rec.scene_2026_date}"

            after_panel = _draw_overlay(
                crop26, feat["geometry"], lon, lat, after_label, width_m, out_size=320, contour_bgr=(0, 235, 255)
            )
            after_clean = _draw_overlay(
                crop26, feat["geometry"], lon, lat, "", width_m, out_size=320, contour_bgr=(0, 235, 255), draw_label=False
            )

            # Save aligned interactive slider frames
            fdir = FRAMES_DIR / aid
            fdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(fdir / "before.png"), before_clean)
            cv2.imwrite(str(fdir / "after.png"), after_clean)
            cv2.imwrite(str(fdir / "sar.png"), sar_clean)
            rec.frame_before_rel = f"frames/{aid}/before.png"
            rec.frame_after_rel = f"frames/{aid}/after.png"
            rec.frame_sar_rel = f"frames/{aid}/sar.png"

            # 4. Centered Monthly Archaeology Strip (exact same width_m!)
            tl_panels: list[np.ndarray] = []
            if include_timeline and timeline_mosaics:
                tl_months: list[str] = []
                tl_exg: list[float] = []
                tl_clouds: list[bool] = []
                for mname in timeline_mosaics:
                    ym = mname[15:22].replace("_", "-")
                    tcrop = (
                        crop24
                        if mname == base_m
                        else client.fetch_centered_crop("basemap", mname, lon, lat, z=15, crop_px=crop_px_z15, single_tile_only=False)
                    )
                    cfrac = _crop_cloud_fraction(tcrop.image)
                    exg_val = compute_exg_inside_polygon(tcrop, feat["geometry"])
                    tl_months.append(ym)
                    tl_exg.append(round(exg_val, 4))
                    tl_clouds.append(cfrac > 0.25)
                    tl_panels.append(
                        _draw_overlay(
                            tcrop, feat["geometry"], lon, lat, ym, width_m, out_size=160, contour_bgr=(0, 220, 255), show_scale=False
                        )
                    )
                rec.timeline_months = tl_months
                rec.timeline_exg = tl_exg
                onset, drop = estimate_onset_month(tl_months, tl_exg, cloud_flags=tl_clouds)
                rec.estimated_onset_month = onset
                rec.exg_drop_max = drop

            card_path = CARDS_DIR / f"{aid}_3m.png"
            header = (
                f"[{bucket}] {rec.zone_name} | {rec.area_ha:.2f} ha | Ventana {int(width_m)}m "
                f"| Onset: {rec.estimated_onset_month or 'estable/pre-2024'}"
            )
            render_forensic_card(aid, sar_panel, before_panel, after_panel, tl_panels, header, card_path)
            rec.card_rel = f"cards/{aid}_3m.png"

        except QuotaExceededError as exc:
            print(f"[planet_forensics] Quota guard triggered at alert {idx}/{len(selected)}: {exc}")
            break
        except Exception as exc:
            print(f"[planet_forensics] Warning on {aid}: {exc}")

        rec.tiles_spent_basemap = quota.session_basemap_tiles - bm_before
        rec.tiles_spent_scene = quota.session_scene_tiles - sc_before
        records.append(rec)
        print(
            f"  [{idx:02d}/{len(selected)}] {aid} ({bucket}) | {int(width_m)}m | 3m={rec.scene_2026_date} "
            f"| onset={rec.estimated_onset_month or '-'} | +tiles(bm={rec.tiles_spent_basemap}, sc={rec.tiles_spent_scene})"
        )

    quota.save()
    manifest_path = PLANET_AUDIT_DIR / f"audit_{output_name}.json"
    manifest_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "attribution": ATTRIBUTION_TEXT,
        "mode": mode,
        "quota": quota.summary(),
        "records": [asdict(r) for r in records],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    html_path = PLANET_AUDIT_DIR / f"report_{output_name}.html"
    build_html_audit_studio(records, quota.summary(), html_path)
    print(f"\n[planet_forensics] Done! Interactive Slider Studio: {html_path}")
    print(f"[planet_forensics] Quota session: {json.dumps(quota.summary()['session'])}")
    return html_path, records


def build_html_audit_studio(
    records: list[AlertAuditRecord],
    quota_summary: dict[str, Any],
    out_html: Path,
) -> None:
    """Build local interactive HTML Forensic Audit Studio with 2024 <-> 2026 Curtain Slider & SAR Overlay."""
    sess = quota_summary.get("session", {})
    cum = quota_summary.get("cumulative", {})
    rec_json = json.dumps([asdict(r) for r in records], ensure_ascii=False)

    cards_html: list[str] = []
    for i, r in enumerate(records):
        gmaps = f"https://www.google.com/maps?q={r.lat},{r.lon}&t=k"
        badge_cls = "badge-draga" if "DRAGA" in r.priority_bucket else ("badge-qhapaq" if "QHAPAQ" in r.priority_bucket else "badge-anp")
        onset_str = r.estimated_onset_month or "Estable / pre-2024"
        front_pill = (
            f'<span class="pill-front">{html.escape(r.front_id)} · {html.escape(r.border_threat or "")}</span>'
            if r.front_id
            else ""
        )
        jury_html = ""
        if r.jury_verdict:
            jury_html = (
                f'<div class="jury"><b>Jurado 2-Agentes:</b> <span class="jv">{html.escape(r.jury_verdict)}</span>'
                f'<div><b>Fiscal:</b> {html.escape(r.jury_prosecutor or "-")}</div>'
                f'<div><b>Escéptico:</b> {html.escape(r.jury_skeptic or "-")}</div></div>'
            )

        slider_html = ""
        if r.frame_before_rel and r.frame_after_rel and r.frame_sar_rel:
            slider_html = f"""
            <div class="compare-wrap">
              <div class="slider-box" data-aid="{html.escape(r.alert_id)}">
                <img class="img-after" src="{html.escape(r.frame_after_rel)}" alt="2026 3m" />
                <img class="img-before" src="{html.escape(r.frame_before_rel)}" alt="2024 Base" style="clip-path:inset(0 50% 0 0)" />
                <img class="img-sar" src="{html.escape(r.frame_sar_rel)}" alt="SAR" style="opacity:0" />
                <div class="divider" style="left:50%"></div>
                <span class="tag tag-l">2024 ({html.escape(str(r.scene_2024_date or ""))})</span>
                <span class="tag tag-r">3m {html.escape(str(r.scene_2026_date or ""))}</span>
              </div>
              <div class="slider-ctrl">
                <label>Cortina 2024 ↔ 2026:
                  <input type="range" min="0" max="100" value="50" oninput="moveCurtain(this)" />
                </label>
                <label>Capa SAR Sentinel:
                  <input type="range" min="0" max="85" value="0" oninput="setSarOpacity(this)" />
                </label>
              </div>
            </div>
            """

        card_img = (
            f'<img class="full-card" src="{html.escape(r.card_rel)}" loading="lazy" alt="{html.escape(r.alert_id)}" />'
            if r.card_rel
            else ""
        )
        cards_html.append(
            f"""
            <article class="card" data-id="{html.escape(r.alert_id)}" data-bucket="{html.escape(r.priority_bucket)}" data-zone="{html.escape(r.zone_id)}">
              <div class="card-head">
                <div>
                  <span class="idx">#{i + 1:02d}</span>
                  <span class="badge {badge_cls}">{html.escape(r.priority_bucket)}</span>
                  <strong>{html.escape(r.alert_id)}</strong>
                  <span class="muted">· {html.escape(r.zone_name)}</span>
                  {front_pill}
                </div>
                <div class="links">
                  <a href="{gmaps}" target="_blank" rel="noopener">Google Sat</a>
                </div>
              </div>
              <div class="meta-grid">
                <div><span>Tipo / Área:</span> {html.escape(r.alert_type)} · <b>{r.area_ha:.2f} ha</b> (encuadre {int(r.window_width_m)}m)</div>
                <div><span>Escena 3m:</span> <b>{html.escape(str(r.scene_2026_date or "-"))}</b> ({html.escape(str(r.scene_2026_id or "Basemap"))})</div>
                <div><span>Aparición persistente:</span> <b>{html.escape(onset_str)}</b> (ΔExG={r.exg_drop_max:.3f})</div>
                <div><span>Legal / Frontera:</span> {html.escape(r.nearest_protected_str or r.legal_status)}</div>
                <div><span>Catastro / REINFO:</span> {html.escape(r.catastro_estado or "-")} / {html.escape(str(r.reinfo_nearby))}</div>
                <div><span>SAR ΔVH / BSI / NDTI:</span> {r.delta_vh_db} dB / {r.s2_bsi} / {r.s2_ndti}</div>
              </div>
              {jury_html}
              <div class="visual-row">
                {slider_html}
                <div class="card-img">{card_img}</div>
              </div>
              <div class="verdict-bar">
                <button class="vbtn" data-v="CONFIRMADO_MINERIA" onclick="setVerdict('{html.escape(r.alert_id)}','CONFIRMADO_MINERIA')">1 · Minería confirmada</button>
                <button class="vbtn" data-v="DRAGA_CONFIRMADA" onclick="setVerdict('{html.escape(r.alert_id)}','DRAGA_CONFIRMADA')">2 · Draga confirmada</button>
                <button class="vbtn" data-v="FALSO_POSITIVO" onclick="setVerdict('{html.escape(r.alert_id)}','FALSO_POSITIVO')">3 · Falso positivo (Hard Neg)</button>
                <button class="vbtn" data-v="DUDOSO" onclick="setVerdict('{html.escape(r.alert_id)}','DUDOSO')">4 · Dudoso / Nubes</button>
                <input class="note-in" placeholder="Nota forense..." oninput="setNote('{html.escape(r.alert_id)}', this.value)" />
              </div>
            </article>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Planet 3m Forensic Slider Studio — mineria-ilegal (LOCAL)</title>
<style>
  :root {{ --bg:#0b0f17; --panel:#111827; --border:#1f2937; --text:#f3f4f6; --muted:#9ca3af; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ position:sticky; top:0; z-index:20; background:#0b0f17f0; backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:12px 20px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }}
  .title h1 {{ margin:0; font-size:1.05rem; }}
  .title p {{ margin:2px 0 0; font-size:0.78rem; color:var(--muted); }}
  .stats {{ display:flex; gap:8px; flex-wrap:wrap; font-size:0.78rem; }}
  .pill {{ background:var(--panel); border:1px solid var(--border); padding:4px 9px; border-radius:999px; }}
  .pill-front {{ background:#312e81; color:#e0e7ff; font-size:0.72rem; padding:2px 7px; border-radius:999px; margin-left:6px; }}
  .controls {{ padding:10px 20px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--border); background:#0f1623; }}
  select, button, input {{ background:var(--panel); color:var(--text); border:1px solid #374151; border-radius:6px; padding:6px 10px; font-size:0.8rem; }}
  button {{ cursor:pointer; }}
  button.primary {{ background:#0284c7; border-color:#0284c7; font-weight:600; }}
  main {{ max-width:1280px; margin:14px auto; padding:0 16px 60px; display:flex; flex-direction:column; gap:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px; }}
  .idx {{ color:var(--muted); font-family:monospace; margin-right:6px; }}
  .badge {{ font-size:0.7rem; font-weight:700; padding:3px 7px; border-radius:4px; margin-right:6px; }}
  .badge-anp {{ background:#7f1d1d; color:#fecaca; }}
  .badge-draga {{ background:#1e3a8a; color:#bfdbfe; }}
  .badge-qhapaq {{ background:#78350f; color:#fde68a; }}
  .muted {{ color:var(--muted); font-size:0.84rem; }}
  .links a {{ color:var(--accent); text-decoration:none; font-size:0.82rem; }}
  .meta-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:5px 12px; font-size:0.78rem; margin-bottom:10px; background:#0b1220; padding:8px 10px; border-radius:6px; }}
  .meta-grid span {{ color:var(--muted); }}
  .visual-row {{ display:grid; grid-template-columns:320px 1fr; gap:12px; align-items:start; }}
  @media (max-width:960px) {{ .visual-row {{ grid-template-columns:1fr; }} }}
  .slider-box {{ position:relative; width:320px; height:320px; overflow:hidden; border-radius:6px; border:1px solid #334155; background:#000; }}
  .slider-box img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:cover; pointer-events:none; }}
  .divider {{ position:absolute; top:0; bottom:0; width:2px; background:#38bdf8; box-shadow:0 0 6px #000; pointer-events:none; }}
  .tag {{ position:absolute; top:6px; font-size:0.68rem; font-weight:700; padding:2px 6px; border-radius:4px; background:#0b0f17cc; }}
  .tag-l {{ left:6px; color:#86efac; }}
  .tag-r {{ right:6px; color:#7dd3fc; }}
  .slider-ctrl {{ margin-top:6px; display:flex; flex-direction:column; gap:4px; font-size:0.74rem; color:var(--muted); }}
  .slider-ctrl label {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
  .slider-ctrl input[type=range] {{ flex:1; padding:0; }}
  .full-card {{ width:100%; height:auto; border-radius:6px; border:1px solid #1f2937; display:block; }}
  .verdict-bar {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; align-items:center; }}
  .vbtn.active {{ border-color:#38bdf8; background:#0c4a6e; font-weight:700; }}
  .note-in {{ flex:1; min-width:180px; }}
  .jury {{ background:#1c1428; border-left:3px solid #c084fc; padding:8px 10px; font-size:0.78rem; margin-bottom:10px; border-radius:4px; }}
  .jv {{ background:#581c87; padding:1px 6px; border-radius:4px; font-weight:700; }}
  .license-banner {{ max-width:1280px; margin:10px auto 0; padding:7px 14px; font-size:0.75rem; color:#fde68a; background:#451a0366; border:1px solid #92400e; border-radius:6px; }}
  @media print {{ header, .controls, .verdict-bar, .slider-ctrl {{ display:none; }} body {{ background:#fff; color:#000; }} .card {{ break-inside:avoid; border:1px solid #ccc; }} }}
</style>
</head>
<body>
<header>
  <div class="title">
    <h1>Planet 3 m Forensic Slider Studio (CO-REGISTRADO · LOCAL)</h1>
    <p>© {html.escape(ATTRIBUTION_TEXT)} · {len(records)} alertas co-registradas 1:1</p>
  </div>
  <div class="stats">
    <span class="pill">Sesión tiles: <b>{sess.get("basemap_tiles", 0)} bm / {sess.get("scene_tiles", 0)} sc</b></span>
    <span class="pill">Cache hits: <b>{sess.get("cache_hits", 0)}</b></span>
    <span class="pill">Total acumulado: <b>{cum.get("total_basemap_tiles", 0)} bm / {cum.get("total_scene_tiles", 0)} sc</b> (0 km²)</span>
    <span class="pill" id="precisionPill">Veredictos: <b>0 / {len(records)}</b></span>
  </div>
</header>
<div class="license-banner">
  <b>Uso local / investigación no comercial:</b> <code>outputs/planet_audit/</code> está excluido de Git y de la licencia MIT. Desliza la cortina 2024 ↔ 2026 o activa la capa SAR Sentinel en cada tarjeta para comparar píxel a píxel.
</div>
<div class="controls">
  <select id="bucketFilter" onchange="applyFilters()">
    <option value="">Todos los grupos</option>
    <option value="ANP_NUEVO_2026">ANP Nuevo 2026</option>
    <option value="DRAGA_CFAR">Dragas CFAR</option>
    <option value="QHAPAQ_NAN">Qhapaq Ñan</option>
  </select>
  <input id="searchBox" placeholder="Filtrar por zona, frente o ID..." oninput="applyFilters()" />
  <button class="primary" onclick="exportVerdicts()">Exportar planet_verdicts_3m.json (cierra el loop de precisión)</button>
  <button onclick="window.print()">Imprimir / Guardar PDF</button>
</div>
<main id="cards">{"".join(cards_html)}</main>
<script>
const RECORDS = {rec_json};
const STORE_KEY = "planet_audit_verdicts_v2";
const state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");

function moveCurtain(inp) {{
  const box = inp.closest('.compare-wrap').querySelector('.slider-box');
  const v = Number(inp.value);
  box.querySelector('.img-before').style.clipPath = `inset(0 ${{100 - v}}% 0 0)`;
  box.querySelector('.divider').style.left = `${{v}}%`;
}}

function setSarOpacity(inp) {{
  const box = inp.closest('.compare-wrap').querySelector('.slider-box');
  box.querySelector('.img-sar').style.opacity = (Number(inp.value) / 100).toFixed(2);
}}

function syncUI() {{
  let done = 0, pos = 0, fp = 0;
  document.querySelectorAll('.card').forEach(el => {{
    const id = el.dataset.id;
    const st = state[id] || {{}};
    if (st.verdict) {{
      done++;
      if (st.verdict === 'CONFIRMADO_MINERIA' || st.verdict === 'DRAGA_CONFIRMADA') pos++;
      if (st.verdict === 'FALSO_POSITIVO') fp++;
    }}
    el.querySelectorAll('.vbtn').forEach(b => b.classList.toggle('active', b.dataset.v === st.verdict));
    const inp = el.querySelector('.note-in');
    if (inp && st.note && inp.value !== st.note) inp.value = st.note;
  }});
  const prec = (pos + fp) > 0 ? ((pos / (pos + fp)) * 100).toFixed(1) + '%' : '-';
  document.getElementById('precisionPill').innerHTML = `Veredictos: <b>${{done}}/${{RECORDS.length}}</b> · Precisión 3m: <b>${{prec}}</b>`;
}}

function setVerdict(id, v) {{
  state[id] = Object.assign({{}}, state[id], {{ verdict: v, updated_at: new Date().toISOString() }});
  localStorage.setItem(STORE_KEY, JSON.stringify(state));
  syncUI();
}}

function setNote(id, note) {{
  state[id] = Object.assign({{}}, state[id], {{ note }});
  localStorage.setItem(STORE_KEY, JSON.stringify(state));
}}

function applyFilters() {{
  const b = document.getElementById('bucketFilter').value;
  const q = document.getElementById('searchBox').value.toLowerCase();
  document.querySelectorAll('.card').forEach(el => {{
    const okB = !b || el.dataset.bucket === b;
    const okQ = !q || el.innerText.toLowerCase().includes(q);
    el.style.display = (okB && okQ) ? '' : 'none';
  }});
}}

function exportVerdicts() {{
  const payload = {{
    exported_at: new Date().toISOString(),
    attribution: "© {ATTRIBUTION_TEXT}",
    verdicts: RECORDS.map(r => Object.assign({{
      alert_id: r.alert_id, zone_id: r.zone_id, biome: r.biome, alert_type: r.alert_type,
      lon: r.lon, lat: r.lat, area_ha: r.area_ha, delta_vh_db: r.delta_vh_db,
      estimated_onset_month: r.estimated_onset_month,
      scene_2026_id: r.scene_2026_id, scene_2026_date: r.scene_2026_date
    }}, state[r.alert_id] || {{ verdict: null }}))
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'planet_verdicts_3m.json';
  a.click();
}}
syncUI();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Planet 3m Co-registered Forensic Judge & Slider Studio")
    parser.add_argument("--mode", default="pilot", choices=("pilot", "anp", "dragas", "qhapaq", "new2026"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--zone", default=None)
    parser.add_argument("--max-basemap-tiles", type=int, default=350)
    parser.add_argument("--max-scene-tiles", type=int, default=260)
    parser.add_argument("--no-timeline", action="store_true")
    parser.add_argument("--output-name", default="pilot")
    args = parser.parse_args()

    run_pilot_forensics(
        mode=args.mode,
        limit=args.limit,
        zone_filter=args.zone,
        max_basemap_tiles=args.max_basemap_tiles,
        max_scene_tiles=args.max_scene_tiles,
        include_timeline=not args.no_timeline,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    main()
