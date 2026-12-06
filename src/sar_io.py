"""Orbit-locked Sentinel-1 RTC STAC search and WarpedVRT metric UTM mosaicking."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from config import DOWNLOAD_WORKERS, MAX_SAR_PASSES, RAW_DIR, ZoneConfig

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def build_metric_grid(zone: ZoneConfig) -> dict[str, Any]:
    """Build an exact metric UTM grid at native pixel resolution (default 10 m)."""
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", zone.utm_crs, *zone.bbox_wgs84)
    res = zone.pixel_size_m
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)
    return {
        "crs": zone.utm_crs,
        "transform": transform,
        "width": width,
        "height": height,
        "bounds_utm": (minx, miny, maxx, maxy),
    }


def search_orbit_locked_passes(
    zone: ZoneConfig,
    date_range: str,
    preferred_orbit: int | None = None,
) -> tuple[tuple[int, str], dict[str, list[Any]]]:
    """Group Sentinel-1 RTC items by (relative_orbit, orbit_state, date) and lock to ONE orbit."""
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=list(zone.bbox_wgs84),
        datetime=date_range,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"Sin escenas Sentinel-1 RTC en {zone.zone_id} ({date_range})")

    by_orbit: dict[tuple[int, str], dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        rel_orb = item.properties.get("sat:relative_orbit")
        orb_dir = item.properties.get("sat:orbit_state", "unknown")
        if rel_orb is None or item.datetime is None:
            continue
        day = item.datetime.strftime("%Y-%m-%d")
        by_orbit[(int(rel_orb), str(orb_dir))][day].append(item)

    if not by_orbit:
        raise RuntimeError(f"Escenas sin metadatos sat:relative_orbit en {zone.zone_id}")

    if preferred_orbit is not None:
        matches = [k for k in by_orbit if k[0] == preferred_orbit]
        chosen_key = matches[0] if matches else max(by_orbit, key=lambda k: len(by_orbit[k]))
    else:
        chosen_key = max(by_orbit, key=lambda k: len(by_orbit[k]))

    passes = dict(sorted(by_orbit[chosen_key].items()))
    return chosen_key, passes


def mosaic_pass_to_geotiff(frames: list[Any], grid: dict[str, Any], out_path: Path) -> Path:
    """Spatially mosaic all frames from one orbit pass onto the UTM grid via WarpedVRT."""
    if out_path.exists():
        return out_path

    bands_out = []
    for band in ("vv", "vh"):
        mosaic = np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
        for item in frames:
            if band not in item.assets:
                continue
            with rasterio.open(item.assets[band].href) as src, WarpedVRT(
                src,
                crs=grid["crs"],
                transform=grid["transform"],
                width=grid["width"],
                height=grid["height"],
                resampling=Resampling.bilinear,
                nodata=np.nan,
            ) as vrt:
                arr = vrt.read(1).astype(np.float32)
                arr[arr <= 0] = np.nan
                fill = np.isnan(mosaic) & np.isfinite(arr)
                mosaic[fill] = arr[fill]
        bands_out.append(mosaic)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=2,
        dtype="float32",
        crs=grid["crs"],
        transform=grid["transform"],
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(bands_out[0], 1)
        dst.write(bands_out[1], 2)
        dst.descriptions = ("VV", "VH")
    return out_path


def _day_of_year(day: str) -> int:
    return datetime.strptime(day, "%Y-%m-%d").timetuple().tm_yday


def match_baseline_by_day_of_year(
    baseline_days: list[str], current_days: list[str]
) -> tuple[list[str], list[dict[str, Any]]]:
    """For each current pass pick the baseline pass closest in day-of-year (circular).

    Baseline days come from the orbit-locked search, so they already share the orbit.
    Candidates are not reused while unused ones remain; if there are fewer baseline
    passes than current passes, reuse is allowed.
    """
    used: set[str] = set()
    chosen: list[str] = []
    offsets: list[dict[str, Any]] = []
    for cur in current_days:
        cur_doy = _day_of_year(cur)

        def dist(b: str) -> int:
            d = abs(_day_of_year(b) - cur_doy)
            return min(d, 365 - d)

        pool = [b for b in baseline_days if b not in used] or baseline_days
        best = min(pool, key=dist)
        used.add(best)
        if best not in chosen:
            chosen.append(best)
        offsets.append({"current_date": cur, "baseline_date": best, "day_of_year_offset": dist(best)})
    return sorted(chosen), offsets


def download_zone_sar(
    zone: ZoneConfig,
    baseline_dates: str,
    current_dates: str,
    max_passes: int = MAX_SAR_PASSES,
) -> dict[str, Any]:
    """Download orbit-locked baseline and current SAR passes + save STAC provenance manifest."""
    grid = build_metric_grid(zone)
    (rel_orb, orb_dir), base_passes = search_orbit_locked_passes(zone, baseline_dates)
    _, curr_passes = search_orbit_locked_passes(zone, current_dates, preferred_orbit=rel_orb)

    curr_days = list(curr_passes.keys())[-max_passes:]
    base_days, doy_offsets = match_baseline_by_day_of_year(list(base_passes.keys()), curr_days)

    zdir = RAW_DIR / zone.zone_id / f"orb_{rel_orb}_{orb_dir}"
    zdir.mkdir(parents=True, exist_ok=True)

    tasks_base = [(base_passes[d], grid, zdir / f"base_{d}.tif") for d in base_days]
    tasks_curr = [(curr_passes[d], grid, zdir / f"curr_{d}.tif") for d in curr_days]
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        base_files = list(pool.map(lambda args: mosaic_pass_to_geotiff(*args), tasks_base))
        curr_files = list(pool.map(lambda args: mosaic_pass_to_geotiff(*args), tasks_curr))

    manifest = {
        "zone_id": zone.zone_id,
        "utm_crs": zone.utm_crs,
        "relative_orbit": rel_orb,
        "orbit_state": orb_dir,
        "baseline_dates": base_days,
        "current_dates": curr_days,
        "day_of_year_offsets": doy_offsets,
        "baseline_stac_ids": {d: [it.id for it in base_passes[d]] for d in base_days},
        "current_stac_ids": {d: [it.id for it in curr_passes[d]] for d in curr_days},
        "baseline_files": [str(p) for p in base_files],
        "current_files": [str(p) for p in curr_files],
    }
    (zdir / "sar_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
