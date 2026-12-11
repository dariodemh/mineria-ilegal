"""
Tiled GPU/CPU SAR Detectors optimized for Laptop RTX 5060 (8 GB VRAM):
1) Lee speckle filter on linear power (preserves pit & riverbank edges).
2) Persistent multi-pass ΔVH forest-to-mining pit detector.
3) Single-pass 2D CA-CFAR metallic/dredge detector on river water masks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import (
    CFAR_BG_RADIUS,
    CFAR_GUARD_RADIUS,
    CFAR_MIN_VV_DB,
    CFAR_Z_THRESHOLD,
    FOREST_VH_MIN_DB,
    JRC_RIVER_OCCURRENCE_MIN,
    PERSISTENCE_MIN_PASSES,
    RIVER_MEANDER_BUFFER_PX,
    SLOPE_MAX_DEG_AMAZONIA,
    TILE_OVERLAP,
    TILE_SIZE,
    VH_DROP_DB,
    WATER_VV_MAX_DB,
)

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:  # Fallback for lightweight CPU test environments
    HAS_TORCH = False
    DEVICE = None

from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, convolve, uniform_filter


def lee_filter_array(img_lin: np.ndarray, win: int = 5, enl: float = 4.4) -> np.ndarray:
    """Lee multiplicative speckle filter on linear SAR power (CUDA if torch+GPU available, else SciPy)."""
    if HAS_TORCH:
        t = torch.from_numpy(img_lin.astype(np.float32)).to(DEVICE)
        return _lee_filter_torch(t, win=win, enl=enl).cpu().numpy()

    valid = np.isfinite(img_lin).astype(np.float32)
    x_clean = np.nan_to_num(img_lin.astype(np.float32), nan=0.0)
    count = np.maximum(uniform_filter(valid, size=win, mode="constant") * (win * win), 1.0)
    mean = (uniform_filter(x_clean, size=win, mode="constant") * (win * win)) / count
    mean_sq = (uniform_filter(x_clean * x_clean, size=win, mode="constant") * (win * win)) / count
    var = np.maximum(mean_sq - mean * mean, 0.0)

    cu2 = 1.0 / enl
    noise_var = (mean * mean) * cu2
    weight = np.clip((var - noise_var) / (var + 1e-8), 0.0, 1.0)
    out = mean + weight * (x_clean - mean)
    out[valid == 0] = np.nan
    return out.astype(np.float32)


def _lee_filter_torch(img_lin: "torch.Tensor", win: int = 5, enl: float = 4.4) -> "torch.Tensor":
    x = img_lin.unsqueeze(0).unsqueeze(0)
    valid = torch.isfinite(x).float()
    x_clean = torch.nan_to_num(x, nan=0.0)
    pad = win // 2

    count = torch.clamp(F.avg_pool2d(valid, win, stride=1, padding=pad) * (win * win), min=1.0)
    mean = (F.avg_pool2d(x_clean, win, stride=1, padding=pad) * (win * win)) / count
    mean_sq = (F.avg_pool2d(x_clean * x_clean, win, stride=1, padding=pad) * (win * win)) / count
    var = torch.clamp(mean_sq - mean * mean, min=0.0)

    noise_var = (mean * mean) * (1.0 / enl)
    weight = torch.clamp((var - noise_var) / (var + 1e-8), min=0.0, max=1.0)
    out = mean + weight * (x_clean - mean)
    out[valid == 0] = float("nan")
    return out.squeeze(0).squeeze(0)


def cfar_dredge_detector(
    vv_db: np.ndarray,
    water_mask: np.ndarray,
    guard_r: int = CFAR_GUARD_RADIUS,
    bg_r: int = CFAR_BG_RADIUS,
    z_thresh: float = CFAR_Z_THRESHOLD,
    min_vv_db: float = CFAR_MIN_VV_DB,
) -> np.ndarray:
    """
    2D Cell-Averaging CFAR detector on single-pass VV (dB) restricted to water_mask.
    Catches metallic/double-bounce river dredges without temporal median smearing.
    """
    ksize = 2 * bg_r + 1
    kernel = np.ones((ksize, ksize), dtype=np.float32)
    kernel[bg_r - guard_r : bg_r + guard_r + 1, bg_r - guard_r : bg_r + guard_r + 1] = 0.0

    if HAS_TORCH:
        t_vv = torch.from_numpy(vv_db.astype(np.float32)).to(DEVICE)
        t_wm = torch.from_numpy(water_mask.astype(bool)).to(DEVICE)
        k = torch.from_numpy(kernel).to(DEVICE).unsqueeze(0).unsqueeze(0)

        valid_w = (t_wm & torch.isfinite(t_vv)).float().unsqueeze(0).unsqueeze(0)
        vv_w = torch.where(valid_w > 0, t_vv.unsqueeze(0).unsqueeze(0), torch.zeros_like(valid_w))

        n_bg = F.conv2d(valid_w, k, padding=bg_r)
        sum_bg = F.conv2d(vv_w, k, padding=bg_r)
        sum_sq = F.conv2d(vv_w * vv_w, k, padding=bg_r)

        mean_bg = sum_bg / torch.clamp(n_bg, min=1.0)
        var_bg = torch.clamp((sum_sq / torch.clamp(n_bg, min=1.0)) - mean_bg * mean_bg, min=0.25)
        z = (t_vv.unsqueeze(0).unsqueeze(0) - mean_bg) / torch.sqrt(var_bg)

        det = (
            t_wm.unsqueeze(0).unsqueeze(0)
            & (n_bg >= 15.0)
            & (z >= z_thresh)
            & (t_vv.unsqueeze(0).unsqueeze(0) >= min_vv_db)
        )
        return det.squeeze(0).squeeze(0).cpu().numpy()

    valid_w = (water_mask & np.isfinite(vv_db)).astype(np.float32)
    vv_w = np.where(valid_w > 0, vv_db.astype(np.float32), 0.0)

    n_bg = convolve(valid_w, kernel, mode="constant", cval=0.0)
    sum_bg = convolve(vv_w, kernel, mode="constant", cval=0.0)
    sum_sq = convolve(vv_w * vv_w, kernel, mode="constant", cval=0.0)

    mean_bg = sum_bg / np.maximum(n_bg, 1.0)
    var_bg = np.maximum((sum_sq / np.maximum(n_bg, 1.0)) - mean_bg * mean_bg, 0.25)
    z = (vv_db - mean_bg) / np.sqrt(var_bg)
    return water_mask & (n_bg >= 15.0) & (z >= z_thresh) & (vv_db >= min_vv_db)


def detect_window(
    base_vv_stack: np.ndarray,
    base_vh_stack: np.ndarray,
    curr_vv_stack: np.ndarray,
    curr_vh_stack: np.ndarray,
    jrc_occ: np.ndarray | None = None,
    jrc_ext: np.ndarray | None = None,
    worldcover: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run both detectors on one tile window (arrays shaped [T, H, W] in linear power)."""
    base_vv = np.nanmedian(base_vv_stack, axis=0)
    base_vh = np.nanmedian(base_vh_stack, axis=0)

    b_vv_db = 10.0 * np.log10(np.clip(lee_filter_array(base_vv), 1e-6, None))
    b_vh_db = 10.0 * np.log10(np.clip(lee_filter_array(base_vh), 1e-6, None))
    T = curr_vv_stack.shape[0]
    struct5 = np.ones((5, 5), dtype=bool)
    meander_k = 2 * RIVER_MEANDER_BUFFER_PX + 1
    meander_struct = np.ones((meander_k, meander_k), dtype=bool)

    water_base = b_vv_db < WATER_VV_MAX_DB
    # Orillas, meandros dinámicos y barras de arena: se excluyen con agua base dilatada 4 px (40 m) + historial fluvial JRC 1984-2021
    water_base_dilated = binary_dilation(water_base, structure=meander_struct)
    jrc_river_hist = np.zeros_like(water_base, dtype=bool)
    if jrc_occ is not None or jrc_ext is not None:
        raw_hist = np.zeros_like(water_base, dtype=bool)
        if jrc_occ is not None:
            raw_hist |= jrc_occ >= JRC_RIVER_OCCURRENCE_MIN
        if jrc_ext is not None:
            raw_hist |= jrc_ext >= 1
        # Dilatar 4 px (40 m) alrededor del cauce histórico 1984-2021 para eliminar barras/islas y erosión lateral de meandros
        jrc_river_hist = binary_dilation(raw_hist, structure=meander_struct)

    # ESA WorldCover 10 m: excluir cultivos (40), pastizales preexistentes (30), urbano (50) y agua (80)
    wc_non_forest = np.zeros_like(water_base, dtype=bool)
    if worldcover is not None:
        wc_non_forest = np.isin(worldcover, (30, 40, 50, 80))

    # Copernicus DEM 30 m: excluir laderas escarpadas (>= 18°) para eliminar layover SAR y deslizamientos en selva alta
    steep_slope = np.zeros_like(water_base, dtype=bool)
    if slope_deg is not None:
        steep_slope = np.isfinite(slope_deg) & (slope_deg >= SLOPE_MAX_DEG_AMAZONIA)

    forest_base = (
        (b_vh_db >= FOREST_VH_MIN_DB)
        & (~water_base_dilated)
        & (~jrc_river_hist)
        & (~wc_non_forest)
        & (~steep_slope)
    )

    c_vv_db_lee = []
    c_vh_lin_lee = []
    for i in range(T):
        c_vv_db_lee.append(10.0 * np.log10(np.clip(lee_filter_array(curr_vv_stack[i]), 1e-6, None)))
        c_vh_lin_lee.append(lee_filter_array(curr_vh_stack[i]))

    # Agua estable (base y todas las pasadas actuales). Cierre 5x5 para no perder el blanco metálico
    # de una draga dentro del cauce, luego erosión de 2 px para quitar orillas.
    # Nota: no filtramos cfar_water por JRC 30m porque ríos auríferos estrechos (~50m como el Cenepa)
    # no siempre aparecen en JRC, mientras que stable_water SAR 10m sí los captura fielmente.
    stable_water = water_base.copy()
    for vv_db in c_vv_db_lee:
        stable_water &= vv_db < WATER_VV_MAX_DB
    stable_closed = binary_closing(stable_water, structure=struct5)
    stable_eroded = binary_erosion(stable_closed, structure=struct5, border_value=1)
    # Ventanas chicas / pocas pasadas: si la erosión deja muy poca agua, usar base & curr
    cfar_water = stable_eroded if stable_eroded.sum() >= 15 else stable_water

    def _normalize(d: np.ndarray) -> np.ndarray:
        """Normalización radiométrica relativa: restar la mediana sobre píxeles estables."""
        stable = (~water_base_dilated) & np.isfinite(d) & (np.abs(d) < 1.5)
        if stable.sum() >= 100:
            return d - np.median(d[stable])
        return d

    pit_hits = np.zeros_like(b_vh_db, dtype=np.float32)
    dredge_hits = np.zeros_like(b_vh_db, dtype=np.float32)

    for i in range(T):
        c_vv_db_raw = 10.0 * np.log10(np.clip(curr_vv_stack[i], 1e-6, None))
        c_vh_db = 10.0 * np.log10(np.clip(c_vh_lin_lee[i], 1e-6, None))
        d_vh = _normalize(c_vh_db - b_vh_db)
        pit_hits += ((d_vh <= VH_DROP_DB) & forest_base).astype(np.float32)
        dredge_hits += cfar_dredge_detector(c_vv_db_raw, cfar_water).astype(np.float32)

    mean_curr_vh_db = 10.0 * np.log10(np.clip(np.nanmean(np.stack(c_vh_lin_lee, axis=0), axis=0), 1e-6, None))
    mean_delta_vh = _normalize(mean_curr_vh_db - b_vh_db).astype(np.float32)
    persistent_pit = (
        (pit_hits >= min(PERSISTENCE_MIN_PASSES, T)) & (mean_delta_vh <= VH_DROP_DB) & forest_base
    ).astype(np.float32)
    return mean_delta_vh, persistent_pit, dredge_hits


def run_tiled_sar_detection(
    base_files: list[str],
    curr_files: list[str],
    out_path: Path,
    jrc_water_tif: Path | None = None,
    worldcover_tif: Path | None = None,
    dem_slope_tif: Path | None = None,
) -> Path:
    """Process full-basin GeoTIFFs in 1024x1024 overlapping windows (VRAM < 2.5 GB on RTX 5060)."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(base_files[0]) as ref:
        H, W = ref.height, ref.width
        profile = ref.profile.copy()

    profile.update(count=3, dtype="float32", nodata=np.nan, compress="deflate", tiled=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_srcs = [rasterio.open(f) for f in base_files]
    curr_srcs = [rasterio.open(f) for f in curr_files]
    jrc_src = rasterio.open(jrc_water_tif) if (jrc_water_tif is not None and jrc_water_tif.exists()) else None
    wc_src = rasterio.open(worldcover_tif) if (worldcover_tif is not None and worldcover_tif.exists()) else None
    dem_src = rasterio.open(dem_slope_tif) if (dem_slope_tif is not None and dem_slope_tif.exists()) else None

    try:
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.descriptions = ("delta_vh_db", "persistent_pit_mask", "cfar_dredge_hits")
            for row in range(0, H, TILE_SIZE):
                for col in range(0, W, TILE_SIZE):
                    r0 = max(0, row - TILE_OVERLAP)
                    c0 = max(0, col - TILE_OVERLAP)
                    r1 = min(H, row + TILE_SIZE + TILE_OVERLAP)
                    c1 = min(W, col + TILE_SIZE + TILE_OVERLAP)
                    win = Window(c0, r0, c1 - c0, r1 - r0)

                    b_vv = np.stack([s.read(1, window=win) for s in base_srcs], axis=0)
                    b_vh = np.stack([s.read(2, window=win) for s in base_srcs], axis=0)
                    c_vv = np.stack([s.read(1, window=win) for s in curr_srcs], axis=0)
                    c_vh = np.stack([s.read(2, window=win) for s in curr_srcs], axis=0)
                    jrc_occ = jrc_src.read(1, window=win) if jrc_src is not None else None
                    jrc_ext = jrc_src.read(2, window=win) if jrc_src is not None else None
                    wc = wc_src.read(1, window=win) if wc_src is not None else None
                    slope = dem_src.read(2, window=win) if (dem_src is not None and dem_src.count >= 2) else None

                    d_vh, pit_mask, drg_hits = detect_window(
                        b_vv,
                        b_vh,
                        c_vv,
                        c_vh,
                        jrc_occ=jrc_occ,
                        jrc_ext=jrc_ext,
                        worldcover=wc,
                        slope_deg=slope,
                    )

                    tr0, tc0 = row - r0, col - c0
                    th, tw = min(TILE_SIZE, H - row), min(TILE_SIZE, W - col)
                    w_out = Window(col, row, tw, th)

                    dst.write(d_vh[tr0 : tr0 + th, tc0 : tc0 + tw], 1, window=w_out)
                    dst.write(pit_mask[tr0 : tr0 + th, tc0 : tc0 + tw], 2, window=w_out)
                    dst.write(drg_hits[tr0 : tr0 + th, tc0 : tc0 + tw], 3, window=w_out)
    finally:
        for s in base_srcs + curr_srcs:
            s.close()
        for s in (jrc_src, wc_src, dem_src):
            if s is not None:
                s.close()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_path
