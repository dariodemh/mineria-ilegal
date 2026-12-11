"""
Phase 3: SuperDove 8-Band (3 m) Scientific Hotspot Planner, Micro-Dredge/Turbidity Analyzer,
and Teacher (3 m) -> Student (10 m) Feature Distillation Builder.

QUOTA & LICENSE SAFETY:
- On Planet Education & Research Basic (3,000 km2/month), Orders API clips incur a 100 km2
  minimum charge per intersecting scene. Therefore `plan_hotspot_orders()` groups alerts into
  compact >=100 km2 hotspot clusters so every scene download validates dozens of alerts at once.
- Order submission is strictly DRY-RUN by default; you must pass `--execute` to spend download km2.
- All outputs stay inside gitignored `data/planet/` and `outputs/planet_audit/`.
  Remember: E&R data is strictly non-commercial; do NOT redistribute raw Planet imagery or
  re-license Planet-derived datasets under commercial-permissive MIT without respecting Planet terms.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, label
from shapely.geometry import shape

from config import DATA_DIR, DOCS_DATA_DIR, PROC_DIR
from src.planet_client import PLANET_AUDIT_DIR, PlanetClient, QuotaGuard

PLANET_SCENES_DIR = DATA_DIR / "planet" / "scenes_8b"
PLANET_SCENES_DIR.mkdir(parents=True, exist_ok=True)

# SuperDove PSB.SD 8-band Surface Reflectance band indices (1-based in ortho_analytic_8b_sr.tif):
# 1: Coastal Blue, 2: Blue, 3: Green I, 4: Green, 5: Yellow, 6: Red, 7: Red Edge, 8: NIR
BAND_COASTAL = 0
BAND_BLUE = 1
BAND_GREEN1 = 2
BAND_GREEN = 3
BAND_YELLOW = 4
BAND_RED = 5
BAND_REDEDGE = 6
BAND_NIR = 7


@dataclass
class HotspotOrderPlan:
    zone_id: str
    alert_count: int
    bbox_wgs84: tuple[float, float, float, float]
    approx_area_km2: float
    estimated_quota_charge_km2: float
    best_scene_id: str | None
    best_scene_date: str | None
    best_scene_cloud: float | None
    order_payload: dict[str, Any] | None


def bbox_area_km2(bbox: tuple[float, float, float, float]) -> float:
    w, s, e, n = bbox
    mid_lat = 0.5 * (s + n)
    km_lat = (n - s) * 111.32
    km_lon = (e - w) * 111.32 * math.cos(math.radians(mid_lat))
    return max(0.0, km_lat * km_lon)


def plan_hotspot_orders(
    geojson_path: Path = DOCS_DATA_DIR / "alerts_forensic.geojson",
    zones: list[str] | None = None,
    min_box_km: float = 10.5,
    start_date: str = "2026-06-01",
    end_date: str = "2026-12-31",
    max_cloud: float = 0.12,
    client: PlanetClient | None = None,
) -> list[HotspotOrderPlan]:
    """
    Cluster high-priority alerts per zone into optimal ~110-250 km2 hotspot boxes so every
    8-band SuperDove scene download maximizes alerts per km2 (avoiding wasted 100 km2 clip minimums).
    Costs 0 quota (only Data API search).
    """
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    feats = data.get("features", [])
    by_zone: dict[str, list[dict[str, Any]]] = {}
    for f in feats:
        zid = str(f.get("properties", {}).get("zone_id", ""))
        if zones and zid not in zones:
            continue
        by_zone.setdefault(zid, []).append(f)

    # Pick top 3 zones by priority alert density if none explicitly specified
    if not zones:
        ranked = sorted(by_zone.items(), key=lambda kv: len(kv[1]), reverse=True)[:3]
    else:
        ranked = [(z, by_zone.get(z, [])) for z in zones if by_zone.get(z)]

    pl = client or PlanetClient(quota=QuotaGuard(max_basemap_tiles=0, max_scene_tiles=0))
    plans: list[HotspotOrderPlan] = []

    for zid, zfeats in ranked:
        pts = [shape(f["geometry"]).representative_point() for f in zfeats]
        lons = np.array([p.x for p in pts], dtype=np.float64)
        lats = np.array([p.y for p in pts], dtype=np.float64)
        # Center on dense median core of alerts, padded to at least min_box_km x min_box_km (~110 km2)
        c_lon = float(np.median(lons))
        c_lat = float(np.median(lats))
        dlat = (min_box_km / 2.0) / 111.32
        dlon = (min_box_km / 2.0) / (111.32 * math.cos(math.radians(c_lat)))

        # Tight core around dense interquartile range, expanded to >= min_box_km
        w = min(float(np.percentile(lons, 20)), c_lon - dlon)
        e = max(float(np.percentile(lons, 80)), c_lon + dlon)
        s = min(float(np.percentile(lats, 20)), c_lat - dlat)
        n = max(float(np.percentile(lats, 80)), c_lat + dlat)

        # Cap max box to ~220 km2 (~15 km side) so 1 single scene covers it cleanly
        max_half_lat = 7.5 / 111.32
        max_half_lon = 7.5 / (111.32 * math.cos(math.radians(c_lat)))
        w, e = max(w, c_lon - max_half_lon), min(e, c_lon + max_half_lon)
        s, n = max(s, c_lat - max_half_lat), min(n, c_lat + max_half_lat)

        bbox = (round(w, 5), round(s, 5), round(e, 5), round(n, 5))
        area = round(bbox_area_km2(bbox), 1)
        charge = round(max(100.0, area), 1)
        inside_count = int(np.sum((lons >= w) & (lons <= e) & (lats >= s) & (lats <= n)))

        scenes = pl.search_best_scenes(c_lon, c_lat, start_date, end_date, max_cloud=max_cloud, limit=5)
        best = scenes[0] if scenes else None
        payload = None
        if best:
            aoi_poly = {
                "type": "Polygon",
                "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
            }
            payload = {
                "name": f"hotspot_8b_{zid}_{best['date']}",
                "products": [
                    {
                        "item_ids": [best["id"]],
                        "item_type": "PSScene",
                        "product_bundle": "analytic_8b_sr_udm2",
                    }
                ],
                "tools": [{"clip": {"aoi": aoi_poly}}],
            }

        plans.append(
            HotspotOrderPlan(
                zone_id=zid,
                alert_count=inside_count,
                bbox_wgs84=bbox,
                approx_area_km2=area,
                estimated_quota_charge_km2=charge,
                best_scene_id=best["id"] if best else None,
                best_scene_date=best["date"] if best else None,
                best_scene_cloud=best["cloud_cover"] if best else None,
                order_payload=payload,
            )
        )
    return plans


def compute_8band_indices(sr_8b: np.ndarray, scale: float = 10000.0) -> dict[str, np.ndarray]:
    """
    Compute 3 m physical spectral indices from SuperDove 8-band Surface Reflectance (`(8, H, W)`).
    Uses bands unavailable at 3 m in Sentinel-2 (Coastal Blue, Green I, Yellow, Red Edge).
    """
    if sr_8b.shape[0] < 8:
        raise ValueError(f"Expected 8 bands (PSB.SD analytic_8b_sr), got {sr_8b.shape[0]}")
    s = np.clip(sr_8b.astype(np.float32) / scale, 0.0, 1.5)
    eps = 1e-4

    blue = s[BAND_BLUE]
    green1 = s[BAND_GREEN1]
    green = s[BAND_GREEN]
    yellow = s[BAND_YELLOW]
    red = s[BAND_RED]
    rededge = s[BAND_REDEDGE]
    nir = s[BAND_NIR]

    ndvi = (nir - red) / (nir + red + eps)
    ndre = (nir - rededge) / (nir + rededge + eps)
    ndwi = (green - nir) / (green + nir + eps)
    # Suspended sediment / alluvial mining turbidity plume index leveraging Yellow + Red vs Blue/GreenI
    turbidity = (yellow + red - green1 - blue) / (yellow + red + green1 + blue + eps)
    # Bare soil / exposed gravel / tailings brightness on 8b
    bare_index = ((red + yellow) - (nir + blue)) / (red + yellow + nir + blue + eps)
    brightness = (blue + green + red + nir) / 4.0

    return {
        "ndvi": ndvi,
        "ndre": ndre,
        "ndwi": ndwi,
        "turbidity": turbidity,
        "bare_index": bare_index,
        "brightness": brightness,
    }


def detect_micro_dredges_and_plumes(
    sr_8b: np.ndarray,
    udm2_clear: np.ndarray | None = None,
    min_dredge_px: int = 2,
    max_dredge_px: int = 35,
) -> dict[str, Any]:
    """
    Detect artisanal river dredges/rafts (6-300 m2 at 3 m resolution) inside open water channels
    and map high-turbidity mining sediment plumes using 8-band SuperDove SR.
    """
    idx = compute_8band_indices(sr_8b)
    valid = np.ones(sr_8b.shape[1:], dtype=bool)
    if udm2_clear is not None:
        valid &= udm2_clear > 0
    valid &= np.any(sr_8b > 0, axis=0)

    # Water mask: positive NDWI or turbid river water (low NDVI, low NIR)
    water = valid & ((idx["ndwi"] > 0.02) | ((idx["ndvi"] < 0.12) & (idx["turbidity"] > 0.05)))
    # Local bright floating anomalies inside water (wooden/metal roofs of dredges pop out in RedEdge+Brightness)
    bg_bright = gaussian_filter(idx["brightness"], sigma=5.0)
    local_contrast = idx["brightness"] - bg_bright
    dredge_cand = valid & (local_contrast > 0.065) & (idx["ndvi"] < 0.25)

    # Require candidate to be surrounded by water in local neighborhood
    water_frac = gaussian_filter(water.astype(np.float32), sigma=4.0)
    dredge_mask = dredge_cand & (water_frac > 0.35)

    labeled, n_comp = label(dredge_mask)
    dredge_centroids: list[tuple[int, int, int]] = []
    clean_dredge_mask = np.zeros_like(dredge_mask)
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(labeled == cid)
        sz = int(ys.size)
        if min_dredge_px <= sz <= max_dredge_px:
            clean_dredge_mask[ys, xs] = True
            dredge_centroids.append((int(np.mean(ys)), int(np.mean(xs)), sz))

    # Mining ponds & bare tailings on land
    mining_pit_mask = valid & (~water) & (idx["bare_index"] > 0.06) & (idx["ndvi"] < 0.22)
    plume_mask = water & (idx["turbidity"] > 0.12)

    return {
        "dredge_mask": clean_dredge_mask,
        "dredge_count": len(dredge_centroids),
        "dredge_centroids_rc_px": dredge_centroids,
        "plume_mask": plume_mask,
        "plume_area_ha": round(float(plume_mask.sum()) * 9.0 / 10000.0, 3),
        "mining_pit_mask": mining_pit_mask,
        "mining_pit_area_ha": round(float(mining_pit_mask.sum()) * 9.0 / 10000.0, 3),
        "indices": idx,
    }


def analyze_8band_geotiff(sr_tif: Path, udm2_tif: Path | None = None) -> dict[str, Any]:
    """Run 3 m 8-band physical analysis on a downloaded local SuperDove GeoTIFF."""
    with rasterio.open(sr_tif) as src:
        sr = src.read()
        crs = src.crs
        transform = src.transform
    udm_clear = None
    if udm2_tif and udm2_tif.exists():
        with rasterio.open(udm2_tif) as usrc:
            udm_clear = usrc.read(1)  # UDM2 band 1 = clear mask (1=clear)
    res = detect_micro_dredges_and_plumes(sr, udm_clear)

    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    dredge_lonlat = []
    for r, c, px_count in res["dredge_centroids_rc_px"]:
        x, y = transform * (c + 0.5, r + 0.5)
        lon, lat = tr.transform(x, y)
        dredge_lonlat.append({"lon": round(lon, 6), "lat": round(lat, 6), "area_m2": px_count * 9})

    return {
        "scene_file": str(sr_tif),
        "dredge_count": res["dredge_count"],
        "dredges": dredge_lonlat,
        "plume_area_ha": res["plume_area_ha"],
        "mining_pit_area_ha": res["mining_pit_area_ha"],
    }


def build_teacher_student_samples(
    zone_id: str,
    planet_sr_tif: Path,
    planet_udm2_tif: Path | None = None,
    max_samples_per_class: int = 1000,
) -> dict[str, Any]:
    """
    Phase 3 Distillation Helper: aligns 3 m SuperDove physical masks (Teacher) onto the cached
    10 m Sentinel-2 composite of `zone_id` (Student) to export paired (X_10m, y_3m) arrays in
    gitignored `outputs/planet_audit/distillation_{zone_id}.npz`.
    """
    s2_path = PROC_DIR / f"s2_{zone_id}.tif"
    if not s2_path.exists():
        raise FileNotFoundError(f"Cached 10 m Sentinel-2 raster not found: {s2_path}")

    with rasterio.open(planet_sr_tif) as psrc:
        sr = psrc.read()
        p_crs = psrc.crs
        p_tr = psrc.transform
    udm = None
    if planet_udm2_tif and planet_udm2_tif.exists():
        with rasterio.open(planet_udm2_tif) as usrc:
            udm = usrc.read(1)

    res = detect_micro_dredges_and_plumes(sr, udm)
    pos_mask = res["mining_pit_mask"]
    neg_mask = (res["indices"]["ndvi"] > 0.55) & (~pos_mask)
    if udm is not None:
        neg_mask &= udm > 0

    with rasterio.open(s2_path) as s2:
        tr = Transformer.from_crs(p_crs, s2.crs, always_xy=True)
        rng = np.random.default_rng(42)
        X_list: list[np.ndarray] = []
        y_list: list[int] = []

        for label_val, mask in ((1, pos_mask), (0, neg_mask)):
            ys, xs = np.where(mask)
            if ys.size == 0:
                continue
            pick = rng.choice(ys.size, size=min(max_samples_per_class, ys.size), replace=False)
            for idx in pick:
                px_x, px_y = p_tr * (float(xs[idx]) + 0.5, float(ys[idx]) + 0.5)
                sx, sy = tr.transform(px_x, px_y)
                try:
                    r, c = s2.index(sx, sy)
                except Exception:
                    continue
                if 0 <= r < s2.height and 0 <= c < s2.width:
                    vals = s2.read(window=rasterio.windows.Window(c, r, 1, 1)).reshape(-1)
                    if np.all(np.isfinite(vals)):
                        X_list.append(vals.astype(np.float32))
                        y_list.append(label_val)

    out_npz = PLANET_AUDIT_DIR / f"distillation_{zone_id}.npz"
    X_arr = np.vstack(X_list) if X_list else np.empty((0, 6), dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.int32)
    np.savez_compressed(out_npz, X=X_arr, y=y_arr)
    return {
        "zone_id": zone_id,
        "samples_total": int(len(y_arr)),
        "positives_3m": int(np.sum(y_arr == 1)),
        "negatives_3m": int(np.sum(y_arr == 0)),
        "output_npz": str(out_npz),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Planet 8-band 3m Hotspot Planner & Analyzer")
    parser.add_argument("--plan", action="store_true", help="Plan optimal >=100 km2 hotspot orders (0 quota, dry-run)")
    parser.add_argument("--zones", nargs="*", default=None, help="Optional zone_ids to plan")
    parser.add_argument("--analyze-tif", type=Path, default=None, help="Analyze a local 8-band SR GeoTIFF")
    parser.add_argument("--udm2-tif", type=Path, default=None, help="Optional matching UDM2 clear mask GeoTIFF")
    args = parser.parse_args()

    if args.analyze_tif:
        res = analyze_8band_geotiff(args.analyze_tif, args.udm2_tif)
        print(json.dumps(res, indent=2))
        return

    plans = plan_hotspot_orders(zones=args.zones)
    out_plan = PLANET_AUDIT_DIR / "hotspot_order_plan_dryrun.json"
    out_plan.write_text(json.dumps([asdict(p) for p in plans], indent=2), encoding="utf-8")
    total_km2 = sum(p.estimated_quota_charge_km2 for p in plans)
    print(f"[planet_analytic_8b] DRY-RUN plan saved to {out_plan} (0 km2 spent)")
    for p in plans:
        print(
            f"  {p.zone_id}: {p.alert_count} alerts in {p.approx_area_km2} km2 "
            f"(est. charge {p.estimated_quota_charge_km2} km2) | scene={p.best_scene_id} ({p.best_scene_date}, cloud={p.best_scene_cloud})"
        )
    print(f"  Total planned charge if executed: ~{total_km2:.1f} km2 / 3,000 km2 monthly quota")


if __name__ == "__main__":
    main()
