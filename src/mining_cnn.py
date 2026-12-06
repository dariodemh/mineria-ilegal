"""
Local PyTorch CUDA inference wrapper for Earthrise / Amazon Mining Watch pretrained CNN weights
(`44px_v2.6_rgb_ir_2021-11-11.h5`, MIT license, https://github.com/earthrise-media/mining-detector).

Converts Keras Sequential HDF5 weights directly into a pure PyTorch nn.Module (zero TensorFlow
dependency) preserving NHWC Flatten channel ordering, runs 4-rotation Test-Time Augmentation (TTA)
on RTX 5060 CUDA (or CPU fallback), and recovers NIR algebraically from our cached Sentinel-2
composite (R, G, B, NDWI -> NIR = G * (1 - NDWI) / (1 + NDWI)) with zero extra downloads.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window

from config import MODELS_DIR

try:
    import h5py

    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = None

AMW_V26_RGBIR_FILENAME = "44px_v2.6_rgb_ir_2021-11-11.h5"
AMW_V26_RGBIR_URL = (
    "https://raw.githubusercontent.com/earthrise-media/mining-detector/main/models/"
    + AMW_V26_RGBIR_FILENAME
)

# Exact channel-wise standardization constants from earthrise-media/mining-detector (dl_utils.py)
# for Sentinel-2 [blue, green, red, nir] (indices 1, 2, 3, 7 of SENTINEL_BANDS)
_BGRN_MEANS = np.array([1175.9235, 1172.4902, 1091.9574, 2491.2354], dtype=np.float32)[:, None, None]
_BGRN_STDS = np.array([398.5558, 504.5570, 748.6153, 893.9428], dtype=np.float32)[:, None, None]

_MODEL_SINGLETON: Any = None


def ensure_amw_weights(models_dir: Path = MODELS_DIR) -> Path | None:
    """Download the 1.43 MB MIT-licensed AMW v2.6_rgb_ir checkpoint if not cached locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / AMW_V26_RGBIR_FILENAME
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    try:
        print(f"[mining_cnn] Descargando pesos MIT de Earthrise/AMW ({AMW_V26_RGBIR_FILENAME})...")
        urllib.request.urlretrieve(AMW_V26_RGBIR_URL, path)
        return path
    except Exception as exc:
        print(f"[mining_cnn] Aviso: no se pudieron descargar pesos AMW CNN ({exc}); se omitirá score CNN.")
        return None


if HAS_TORCH:

    class AMWConvNetV26RGBIR(nn.Module):
        """Exact PyTorch port of Earthrise/AMW 44px_v2.6_rgb_ir Keras Sequential CNN."""

        def __init__(self, h5_path: Path | None = None) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 16, kernel_size=3, padding=1)
            self.pool1 = nn.MaxPool2d(3, stride=3)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.pool2 = nn.MaxPool2d(2, stride=2)
            self.fc1 = nn.Linear(7 * 7 * 32, 64)
            self.fc2 = nn.Linear(64, 64)
            self.fc3 = nn.Linear(64, 64)
            self.fc4 = nn.Linear(64, 2)
            if h5_path is not None:
                self.load_keras_h5(h5_path)

        def load_keras_h5(self, h5_path: Path) -> None:
            if not HAS_H5PY:
                raise RuntimeError("h5py is required to load Keras .h5 weights")
            with h5py.File(h5_path, "r") as f:
                mw = f["model_weights"]
                for layer, name in ((self.conv1, "conv2d_8"), (self.conv2, "conv2d_9")):
                    k = mw[f"{name}/{name}/kernel:0"][:]  # (kH, kW, inC, outC)
                    b = mw[f"{name}/{name}/bias:0"][:]
                    layer.weight.data.copy_(torch.from_numpy(k.transpose(3, 2, 0, 1)))
                    layer.bias.data.copy_(torch.from_numpy(b))
                for layer, name in (
                    (self.fc1, "dense_28"),
                    (self.fc2, "dense_29"),
                    (self.fc3, "dense_30"),
                    (self.fc4, "dense_31"),
                ):
                    k = mw[f"{name}/{name}/kernel:0"][:]  # (inF, outF)
                    b = mw[f"{name}/{name}/bias:0"][:]
                    layer.weight.data.copy_(torch.from_numpy(k.T))
                    layer.bias.data.copy_(torch.from_numpy(b))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = self.pool1(torch.relu(self.conv1(x)))
            x = self.pool2(torch.relu(self.conv2(x)))
            # Keras Flatten operates in NHWC layout; permute before flattening so Dense weights align exactly
            x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = torch.relu(self.fc3(x))
            return torch.softmax(self.fc4(x), dim=-1)


def _get_model() -> Any | None:
    global _MODEL_SINGLETON
    if _MODEL_SINGLETON is not None:
        return _MODEL_SINGLETON
    if not (HAS_TORCH and HAS_H5PY):
        return None
    h5_path = ensure_amw_weights()
    if h5_path is None:
        return None
    model = AMWConvNetV26RGBIR(h5_path).eval().to(DEVICE)
    _MODEL_SINGLETON = model
    return model


def _prepare_bgrn_patch(arr_4: np.ndarray) -> np.ndarray | None:
    """
    Convert a (4, 44, 44) window [R, G, B, NDWI] from *_s2_optical.tif into
    standardized [B, G, R, NIR] input matching Earthrise/AMW v2.6_rgb_ir.
    """
    if arr_4.shape != (4, 44, 44):
        return None
    if np.isnan(arr_4[:3]).mean() > 0.35:
        return None

    r, g, b, ndwi = arr_4[0], arr_4[1], arr_4[2], arr_4[3]
    # Exact algebraic inversion of NDWI = (G - NIR) / (G + NIR)
    nir = np.clip(g * (1.0 - ndwi) / np.clip(1.0 + ndwi, 0.05, 2.0), 0.0, 1.0)

    def _fill(band: np.ndarray, default: float) -> np.ndarray:
        fin = band[np.isfinite(band)]
        val = float(np.median(fin)) if len(fin) else default
        return np.nan_to_num(band, nan=val)

    bgrn = np.stack(
        [_fill(b, 0.12), _fill(g, 0.14), _fill(r, 0.13), _fill(nir, 0.25)],
        axis=0,
    ).astype(np.float32)
    return ((bgrn * 10000.0) - _BGRN_MEANS) / _BGRN_STDS


def score_utm_centroids_cnn(
    s2_optical_tif: Path | None,
    centroids_xy: list[tuple[float, float]],
    batch_size: int = 128,
) -> list[float | None]:
    """
    Score a list of UTM (x, y) centroids against a cached 6/7-band *_s2_optical.tif using
    Earthrise/AMW v2.6_rgb_ir CNN with 4-rotation TTA on RTX 5060 CUDA.
    Returns a list of probabilities in [0.0, 1.0] (or None where S2 is cloudy/unavailable).
    """
    n = len(centroids_xy)
    out: list[float | None] = [None] * n
    if n == 0 or s2_optical_tif is None or not s2_optical_tif.exists():
        return out

    model = _get_model()
    if model is None:
        return out

    valid_idx: list[int] = []
    patches: list[np.ndarray] = []

    with rasterio.open(s2_optical_tif) as src:
        if src.count < 6:
            return out
        for i, (ux, uy) in enumerate(centroids_xy):
            r, c = src.index(ux, uy)
            win = Window(c - 22, r - 22, 44, 44)
            arr = src.read([1, 2, 3, 6], window=win, boundless=True, fill_value=np.nan).astype(np.float32)
            norm = _prepare_bgrn_patch(arr)
            if norm is not None:
                valid_idx.append(i)
                patches.append(norm)

    if not patches:
        return out

    # Batched 4-rotation TTA inference on GPU
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            chunk = patches[start : start + batch_size]
            # Build (4 * B, 4, 44, 44) stack for 0/90/180/270 deg rotations
            rots = []
            for p in chunk:
                rots.append(p)
                rots.append(np.rot90(p, 1, (1, 2)).copy())
                rots.append(np.rot90(p, 2, (1, 2)).copy())
                rots.append(np.rot90(p, 3, (1, 2)).copy())
            tensor = torch.from_numpy(np.stack(rots, axis=0)).to(DEVICE)
            probs = model(tensor)[:, 1].view(len(chunk), 4).mean(dim=1).cpu().numpy()
            for j, prob in enumerate(probs):
                out[valid_idx[start + j]] = round(float(prob), 3)

    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
