"""
Parallel Physical Detector for Arid, Desert & High-Andean Zones (Puno/Ananea, Pataz, Secocha, Nasca):
Unlike the Amazonia forest-loss engine (negative ΔVH), arid/puna mining leaves three distinct signatures:
1) Persistent positive SAR ΔVV (>= +2.6 dB): new metal-roofed camps, processing plants, machinery, rock dumps.
2) Optical Sentinel-2 new tailings/cyanidation ponds: ΔNDWI >= +0.14 & NDWI_curr >= 0.0 (outside JRC lakes & snow).
3) Optical Sentinel-2 fresh earth/waste-rock excavation: ΔBSI >= +0.10 & BSI_curr >= 0.08 (outside cities & snow).

Outputs the same 3-band GeoTIFF contract as gpu_detectors.py so vectorization, 4-panel PNGs,
multi-agent audit, and the web map work seamlessly across both biomes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from config import (
    ARID_LOMAS_BSI_DROP,
    ARID_LOMAS_NDVI_GAIN,
    ARID_LOMAS_NDVI_MIN,
    ARID_NDSI_SNOW_MAX,
    ARID_S2_BSI_GAIN,
    ARID_S2_NDWI_GAIN,
    ARID_VV_GAIN_DB,
    JRC_RIVER_OCCURRENCE_MIN,
    PERSISTENCE_MIN_PASSES,
    SLOPE_MAX_DEG_ARID,
    TILE_OVERLAP,
    TILE_SIZE,
)
from src.gpu_detectors import HAS_TORCH, lee_filter_array

if HAS_TORCH:
    import torch


def detect_arid_window(
    base_vv_stack: np.ndarray,
    curr_vv_stack: np.ndarray,
    s2_base_bsi: np.ndarray | None = None,
    s2_base_ndwi: np.ndarray | None = None,
    s2_curr_bsi: np.ndarray | None = None,
    s2_curr_ndwi: np.ndarray | None = None,
    s2_curr_ndsi: np.ndarray | None = None,
    worldcover: np.ndarray | None = None,
    jrc_occ: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    s2_base_ndvi: np.ndarray | None = None,
    s2_curr_ndvi: np.ndarray | None = None,
    s2_abs_rgb_diff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run arid/Andean mining expansion detection on one tile window.
    Returns:
      - mean_delta_vv_db: float32 (Band 1)
      - infra_or_dump_mask: float32 0/1 (Band 2 — camps, plants, waste-rock / fresh excavation)
      - tailings_pond_mask: float32 0/1 (Band 3 — new cyanidation / tailings water ponds)
    """
    base_vv = np.nanmedian(base_vv_stack, axis=0)
    b_vv_db = 10.0 * np.log10(np.clip(lee_filter_array(base_vv), 1e-6, None))
    T = curr_vv_stack.shape[0]
    struct5 = np.ones((5, 5), dtype=bool)

    # Exclude pre-existing cropland (40), cities (50), snow/ice (70), permanent water (80), historical JRC lakes, and active snow
    excluded = np.zeros_like(b_vv_db, dtype=bool)
    if worldcover is not None:
        # Dilate cropland, built-up & permanent water so irrigated valley edges/urban borders don't trigger
        wc_mask = np.isin(worldcover, (40, 50, 70, 80))
        excluded |= binary_dilation(wc_mask, structure=struct5)
    if jrc_occ is not None:
        excluded |= binary_dilation(jrc_occ >= JRC_RIVER_OCCURRENCE_MIN, structure=struct5)
    if s2_curr_ndsi is not None:
        snow = np.isfinite(s2_curr_ndsi) & (s2_curr_ndsi >= ARID_NDSI_SNOW_MAX)
        excluded |= binary_dilation(snow, structure=struct5)
    if slope_deg is not None:
        # Exclude steep canyon walls (> 30°) to suppress SAR layover/foreshortening in Pataz / Secocha / Ananea
        excluded |= np.isfinite(slope_deg) & (slope_deg >= SLOPE_MAX_DEG_ARID)

    valid_land = ~excluded

    def _norm_vv(d: np.ndarray) -> np.ndarray:
        stable = valid_land & np.isfinite(d) & (np.abs(d) < 1.5)
        if stable.sum() >= 100:
            return d - np.median(d[stable])
        return d

    gain_hits = np.zeros_like(b_vv_db, dtype=np.float32)
    c_vv_lin_lee = []
    for i in range(T):
        c_lin = lee_filter_array(curr_vv_stack[i])
        c_vv_lin_lee.append(c_lin)
        c_db = 10.0 * np.log10(np.clip(c_lin, 1e-6, None))
        d_vv = _norm_vv(c_db - b_vv_db)
        gain_hits += ((d_vv >= ARID_VV_GAIN_DB) & valid_land).astype(np.float32)

    mean_curr_vv_db = 10.0 * np.log10(np.clip(np.nanmean(np.stack(c_vv_lin_lee, axis=0), axis=0), 1e-6, None))
    mean_delta_vv = _norm_vv(mean_curr_vv_db - b_vv_db).astype(np.float32)

    # Suppress seasonal desert vegetation / coastal Lomas bloom (e.g. Lomas de Chala / Atico / Suyo):
    # Real mining plants/dumps never turn bare desert emerald-green!
    green_bloom = np.zeros_like(valid_land, dtype=bool)
    if s2_base_ndvi is not None and s2_curr_ndvi is not None:
        fin_v = np.isfinite(s2_base_ndvi) & np.isfinite(s2_curr_ndvi)
        dndvi = s2_curr_ndvi - s2_base_ndvi
        green_bloom |= fin_v & (dndvi >= ARID_LOMAS_NDVI_GAIN) & (s2_curr_ndvi >= ARID_LOMAS_NDVI_MIN)
    if s2_base_bsi is not None and s2_curr_bsi is not None:
        fin_b = np.isfinite(s2_base_bsi) & np.isfinite(s2_curr_bsi)
        dbsi_check = s2_curr_bsi - s2_base_bsi
        green_bloom |= fin_b & (dbsi_check <= ARID_LOMAS_BSI_DROP) & (s2_curr_bsi <= 0.08)

    # Optical corroboration for SAR ΔVV+: coastal desert garúa/dew raises bare sand VV by +4..+5.5 dB
    # with zero optical change (|ΔRGB| < 0.025 & |ΔBSI| < 0.030). Require optical change OR strong metallic jump (>= 6.0 dB).
    opt_corrob = np.ones_like(valid_land, dtype=bool)
    if s2_abs_rgb_diff is not None and s2_base_bsi is not None and s2_curr_bsi is not None:
        fin_opt = np.isfinite(s2_abs_rgb_diff) & np.isfinite(s2_base_bsi) & np.isfinite(s2_curr_bsi)
        changed = (s2_abs_rgb_diff >= 0.025) | (np.abs(s2_curr_bsi - s2_base_bsi) >= 0.030)
        # If optical is cloudy/missing (not fin_opt), allow strong SAR; if clear, require change or strong metallic (>= 6.0 dB)
        opt_corrob = (~fin_opt) | changed | (mean_delta_vv >= 6.0)

    # Signal 1: Persistent SAR positive backscatter jump (new camps/plants/machinery/talus)
    sar_infra = (
        (gain_hits >= min(PERSISTENCE_MIN_PASSES, T))
        & (mean_delta_vv >= ARID_VV_GAIN_DB)
        & valid_land
        & (~green_bloom)
        & opt_corrob
    )

    # Signal 2 & 3: Optical Sentinel-2 2024->2026 new tailings ponds & fresh rock/earth excavation
    opt_earth = np.zeros_like(valid_land, dtype=bool)
    tailings_pond = np.zeros_like(valid_land, dtype=bool)
    if s2_base_bsi is not None and s2_curr_bsi is not None:
        fin_bsi = np.isfinite(s2_base_bsi) & np.isfinite(s2_curr_bsi)
        dbsi = s2_curr_bsi - s2_base_bsi
        # Require optical BSI jump AND corroborate with SAR disturbance (|ΔVV| >= 1.2 dB) to suppress sun-angle shadows
        opt_earth = (
            fin_bsi
            & (dbsi >= ARID_S2_BSI_GAIN)
            & (s2_curr_bsi >= 0.08)
            & (np.abs(mean_delta_vv) >= 1.2)
            & valid_land
        )

    if s2_base_ndwi is not None and s2_curr_ndwi is not None:
        fin_w = np.isfinite(s2_base_ndwi) & np.isfinite(s2_curr_ndwi)
        dndwi = s2_curr_ndwi - s2_base_ndwi
        # New water/tailings pond: NDWI rises strongly into positive water territory outside historical JRC water/snow
        tailings_pond = (
            fin_w
            & (dndwi >= ARID_S2_NDWI_GAIN)
            & (s2_curr_ndwi >= 0.0)
            & (s2_base_ndwi < 0.0)
            & valid_land
        )

    infra_or_dump = (sar_infra | opt_earth).astype(np.float32)
    return mean_delta_vv, infra_or_dump, tailings_pond.astype(np.float32)


def run_tiled_arid_detection(
    base_files: list[str],
    curr_files: list[str],
    out_path: Path,
    s2_base_tif: Path | None = None,
    s2_curr_tif: Path | None = None,
    worldcover_tif: Path | None = None,
    jrc_water_tif: Path | None = None,
    dem_slope_tif: Path | None = None,
) -> Path:
    """Process full arid/Andean corridor GeoTIFFs in 1024x1024 overlapping tiles on RTX 5060."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(base_files[0]) as ref:
        H, W = ref.height, ref.width
        profile = ref.profile.copy()

    profile.update(count=3, dtype="float32", nodata=np.nan, compress="deflate", tiled=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_srcs = [rasterio.open(f) for f in base_files]
    curr_srcs = [rasterio.open(f) for f in curr_files]
    s2b_src = rasterio.open(s2_base_tif) if (s2_base_tif and s2_base_tif.exists()) else None
    s2c_src = rasterio.open(s2_curr_tif) if (s2_curr_tif and s2_curr_tif.exists()) else None
    wc_src = rasterio.open(worldcover_tif) if (worldcover_tif and worldcover_tif.exists()) else None
    jrc_src = rasterio.open(jrc_water_tif) if (jrc_water_tif and jrc_water_tif.exists()) else None
    dem_src = rasterio.open(dem_slope_tif) if (dem_slope_tif and dem_slope_tif.exists()) else None

    try:
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.descriptions = ("delta_vv_db", "arid_infra_dump_mask", "arid_tailings_pond_mask")
            for row in range(0, H, TILE_SIZE):
                for col in range(0, W, TILE_SIZE):
                    r0 = max(0, row - TILE_OVERLAP)
                    c0 = max(0, col - TILE_OVERLAP)
                    r1 = min(H, row + TILE_SIZE + TILE_OVERLAP)
                    c1 = min(W, col + TILE_SIZE + TILE_OVERLAP)
                    win = Window(c0, r0, c1 - c0, r1 - r0)

                    b_vv = np.stack([s.read(1, window=win) for s in base_srcs], axis=0)
                    c_vv = np.stack([s.read(1, window=win) for s in curr_srcs], axis=0)

                    s2b_bsi = s2b_src.read(4, window=win) if (s2b_src and s2b_src.count >= 4) else None
                    s2b_ndwi = s2b_src.read(6, window=win) if (s2b_src and s2b_src.count >= 6) else None
                    s2c_bsi = s2c_src.read(4, window=win) if (s2c_src and s2c_src.count >= 4) else None
                    s2c_ndwi = s2c_src.read(6, window=win) if (s2c_src and s2c_src.count >= 6) else None
                    s2c_ndsi = s2c_src.read(7, window=win) if (s2c_src and s2c_src.count >= 7) else None
                    # Recover NDVI & optical RGB delta from cached S2 2024 vs 2026 to suppress coastal lomas & desert dew
                    s2b_ndvi = s2c_ndvi = s2_rgb_diff = None
                    if s2b_src and s2b_src.count >= 6 and s2b_ndwi is not None:
                        rgb_b = s2b_src.read([1, 2, 3], window=win).astype(np.float32)
                        rb, gb = rgb_b[0], rgb_b[1]
                        nir_b = np.clip(gb * (1.0 - s2b_ndwi) / np.clip(1.0 + s2b_ndwi, 0.05, 2.0), 0.0, 1.0)
                        s2b_ndvi = (nir_b - rb) / np.clip(nir_b + rb, 1e-4, None)
                    else:
                        rgb_b = None
                    if s2c_src and s2c_src.count >= 6 and s2c_ndwi is not None:
                        rgb_c = s2c_src.read([1, 2, 3], window=win).astype(np.float32)
                        rc, gc = rgb_c[0], rgb_c[1]
                        nir_c = np.clip(gc * (1.0 - s2c_ndwi) / np.clip(1.0 + s2c_ndwi, 0.05, 2.0), 0.0, 1.0)
                        s2c_ndvi = (nir_c - rc) / np.clip(nir_c + rc, 1e-4, None)
                    else:
                        rgb_c = None
                    if rgb_b is not None and rgb_c is not None:
                        s2_rgb_diff = np.nanmean(np.abs(rgb_c - rgb_b), axis=0).astype(np.float32)
                    wc = wc_src.read(1, window=win) if wc_src else None
                    jrc_occ = jrc_src.read(1, window=win) if jrc_src else None
                    slope = dem_src.read(2, window=win) if (dem_src and dem_src.count >= 2) else None

                    d_vv, infra_m, pond_m = detect_arid_window(
                        b_vv,
                        c_vv,
                        s2_base_bsi=s2b_bsi,
                        s2_base_ndwi=s2b_ndwi,
                        s2_curr_bsi=s2c_bsi,
                        s2_curr_ndwi=s2c_ndwi,
                        s2_curr_ndsi=s2c_ndsi,
                        worldcover=wc,
                        jrc_occ=jrc_occ,
                        slope_deg=slope,
                        s2_base_ndvi=s2b_ndvi,
                        s2_curr_ndvi=s2c_ndvi,
                        s2_abs_rgb_diff=s2_rgb_diff,
                    )

                    tr0, tc0 = row - r0, col - c0
                    th, tw = min(TILE_SIZE, H - row), min(TILE_SIZE, W - col)
                    w_out = Window(col, row, tw, th)

                    dst.write(d_vv[tr0 : tr0 + th, tc0 : tc0 + tw], 1, window=w_out)
                    dst.write(infra_m[tr0 : tr0 + th, tc0 : tc0 + tw], 2, window=w_out)
                    dst.write(pond_m[tr0 : tr0 + th, tc0 : tc0 + tw], 3, window=w_out)
    finally:
        for s in base_srcs + curr_srcs:
            s.close()
        for s in (s2b_src, s2c_src, wc_src, jrc_src, dem_src):
            if s is not None:
                s.close()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_path
