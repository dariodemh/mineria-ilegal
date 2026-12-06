"""
Sentinel-2 L2A optical confirmation with:
- Multi-MGRS tile balanced selection (eliminates blank half-basin gaps like Ucayali)
- Parallel WarpedVRT downloads (ThreadPoolExecutor)
- Official SCL cloud/shadow masking
- Tiled RTX 5060 CUDA nanmedian + spectral indices: R, G, B, BSI, NDTI, NDWI
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from config import DOWNLOAD_WORKERS, PROC_DIR, S2_CURRENT_DATES, TILE_SIZE, ZoneConfig
from src.sar_io import STAC_URL, build_metric_grid

try:
    import torch

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = None

# Sentinel-2 Scene Classification Layer (SCL) invalid classes:
# 0=no data, 1=saturated, 3=cloud shadow, 8=cloud medium prob, 9=cloud high prob, 10=thin cirrus
SCL_INVALID_CLASSES = (0, 1, 3, 8, 9, 10)
BAND_KEYS = ("B04", "B03", "B02", "B08", "B11")


def _select_balanced_mgrs_scenes(items: list[Any], per_tile: int = 4, max_total: int = 16) -> list[Any]:
    """Select the least-cloudy scenes evenly across every MGRS tile covering the basin."""
    by_tile: dict[str, list[Any]] = defaultdict(list)
    for it in items:
        tile = it.properties.get("s2:mgrs_tile") or it.id.split("_")[2] if "_" in it.id else "default"
        by_tile[str(tile)].append(it)

    selected: list[Any] = []
    for tile in sorted(by_tile):
        ranked = sorted(by_tile[tile], key=lambda x: x.properties.get("eo:cloud_cover", 100.0))
        selected.extend(ranked[:per_tile])
    return selected[:max_total]


def _read_single_scene(item: Any, grid: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Read and SCL-mask one Sentinel-2 L2A scene onto the metric UTM grid."""
    if "SCL" not in item.assets:
        return None
    try:
        with rasterio.open(item.assets["SCL"].href) as src, WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=Resampling.nearest,
        ) as vrt:
            scl = vrt.read(1)
        valid_mask = ~np.isin(scl, SCL_INVALID_CLASSES)
        if not np.any(valid_mask):
            return None

        out: dict[str, np.ndarray] = {}
        for b in BAND_KEYS:
            if b not in item.assets:
                return None
            with rasterio.open(item.assets[b].href) as src, WarpedVRT(
                src,
                crs=grid["crs"],
                transform=grid["transform"],
                width=grid["width"],
                height=grid["height"],
                resampling=Resampling.bilinear,
                nodata=np.nan,
            ) as vrt:
                arr = vrt.read(1).astype(np.float32) / 10000.0
                arr[~valid_mask] = np.nan
                out[b] = arr
        return out
    except Exception as exc:
        print(f"[s2_confirm] Aviso escena {item.id}: {exc}")
        return None


def _tiled_nanmedian_gpu(stack: list[np.ndarray]) -> np.ndarray:
    """Compute pixelwise nanmedian across scenes using 1024x1024 GPU tiles to save RAM & time."""
    H, W = stack[0].shape
    out = np.full((H, W), np.nan, dtype=np.float32)
    n = len(stack)

    for r0 in range(0, H, TILE_SIZE):
        r1 = min(H, r0 + TILE_SIZE)
        for c0 in range(0, W, TILE_SIZE):
            c1 = min(W, c0 + TILE_SIZE)
            tile = np.stack([s[r0:r1, c0:c1] for s in stack], axis=0)
            if HAS_TORCH and DEVICE is not None and DEVICE.type == "cuda":
                t = torch.from_numpy(tile).to(DEVICE)
                med = torch.nanmedian(t, dim=0).values.cpu().numpy()
                out[r0:r1, c0:c1] = med
            else:
                with np.errstate(all="ignore"):
                    out[r0:r1, c0:c1] = np.nanmedian(tile, axis=0)
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def download_and_compute_s2_optical(
    zone: ZoneConfig,
    per_tile: int = 4,
    max_total: int = 16,
    force: bool = False,
    date_range: str = S2_CURRENT_DATES,
    suffix: str = "s2_optical",
    min_bands: int = 6,
) -> Path | None:
    """
    Build a cloud-masked (SCL) Sentinel-2 median composite aligned to the exact SAR UTM grid.
    Outputs 7 bands: R (B04), G (B03), B (B02), BSI (bare soil), NDTI (turbidity), NDWI (water), NDSI (snow).
    """
    out_path = PROC_DIR / f"{zone.zone_id}_{suffix}.tif"
    if out_path.exists() and not force:
        with rasterio.open(out_path) as existing:
            if existing.count >= min_bands:
                return out_path

    grid = build_metric_grid(zone)
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=list(zone.bbox_wgs84),
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 55}},
    )
    all_items = list(search.items())
    items = _select_balanced_mgrs_scenes(all_items, per_tile=per_tile, max_total=max_total)
    if not items:
        return None

    print(f"  [s2_confirm] {zone.zone_id} ({suffix}): descargando {len(items)} escenas multi-MGRS en paralelo...")
    stacks: dict[str, list[np.ndarray]] = {k: [] for k in BAND_KEYS}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        results = list(pool.map(lambda it: _read_single_scene(it, grid), items))

    for res in results:
        if res is None:
            continue
        for b in BAND_KEYS:
            stacks[b].append(res[b])

    if not stacks["B04"]:
        return None

    med = {k: _tiled_nanmedian_gpu(v) for k, v in stacks.items()}
    red, green, blue, nir, swir = med["B04"], med["B03"], med["B02"], med["B08"], med["B11"]
    eps = 1e-6

    bsi = ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + eps)
    ndti = (red - green) / (red + green + eps)
    ndwi = (green - nir) / (green + nir + eps)
    ndsi = (green - swir) / (green + swir + eps)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=7,
        dtype="float32",
        crs=grid["crs"],
        transform=grid["transform"],
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(red, 1)
        dst.write(green, 2)
        dst.write(blue, 3)
        dst.write(bsi.astype(np.float32), 4)
        dst.write(ndti.astype(np.float32), 5)
        dst.write(ndwi.astype(np.float32), 6)
        dst.write(ndsi.astype(np.float32), 7)
        dst.descriptions = ("R", "G", "B", "BSI", "NDTI", "NDWI", "NDSI")
    return out_path
