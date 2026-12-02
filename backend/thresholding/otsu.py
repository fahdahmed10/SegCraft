"""Global and local Otsu thresholding."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .common import (_edge_to_threshold, _fold_hists, _hist256, _interp_to_image,
                     _local_meta, _tile_setup, to_gray_uint8)


def _otsu_batch(hists: np.ndarray, bins: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Otsu on N histograms (N, 256) at once -> (T (N,) intensities, sigma_b (N, bins), sigma_total (N,))."""
    h = _fold_hists(hists, bins)
    p = h / np.maximum(h.sum(axis=1, keepdims=True), 1.0)
    idx = np.arange(bins, dtype=np.float64)
    omega = np.cumsum(p, axis=1)                  # class-0 probability for every candidate t
    mu = np.cumsum(p * idx, axis=1)
    mu_t = mu[:, -1:]
    denom = omega * (1.0 - omega)
    num = (mu_t * omega - mu) ** 2
    sigma_b = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12)
    k = np.argmax(sigma_b, axis=1)                # class 0 = bins 0..k
    T = _edge_to_threshold(k + 1, bins)           # highest intensity of class 0
    sigma_total = np.sum(p * (idx - mu_t) ** 2, axis=1)
    return T, sigma_b, sigma_total


def otsu_threshold(img: np.ndarray, bins: int = 256) -> Tuple[np.ndarray, Dict[str, Any]]:
    """GLOBAL Otsu threshold, fully vectorized. Returns (binary uint8: 255 where img > T, metadata).
    `bins` < 256 quantizes the histogram first (coarser, faster, less precise)."""
    img = to_gray_uint8(img)
    bins = int(np.clip(bins, 2, 256))
    Tv, sigma_b, sigma_total = _otsu_batch(_hist256(img)[None, :], bins)
    T, sigma_b, sigma_total = int(Tv[0]), sigma_b[0], float(sigma_total[0])
    out = np.where(img > T, 255, 0).astype(np.uint8)
    best = float(sigma_b.max())
    meta: Dict[str, Any] = {
        "method": "otsu", "mode": "global", "threshold": T, "bins": bins,
        "between_class_variance": best,
        "separability": best / sigma_total if sigma_total > 0 else 0.0,
        "diagnostics": {"candidate_thresholds": _edge_to_threshold(np.arange(1, bins + 1), bins),
                        "sigma_b": sigma_b},
    }
    return out, meta


def otsu_threshold_local(img: np.ndarray, window: int = 64, overlap: float = 0.5, bins: int = 256,
                         min_std: float = 8.0, C: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """LOCAL Otsu: Otsu's criterion on every overlapping tile, per-tile T bilinearly interpolated into a
    smooth map T(x, y); out = 255 where img > T(x, y) - C.

    window: tile side in px. overlap: fraction shared by neighbouring tiles (quantized to 1 - 1/m).
    min_std: tiles with intensity std below this use the global T. C: bias subtracted from the map (0 = exact).
    """
    img = to_gray_uint8(img)
    bins = int(np.clip(bins, 2, 256))
    lay, win, valid = _tile_setup(img, window, overlap, min_std)
    _, g_meta = otsu_threshold(img, bins)
    tile_T = np.full(win.shape[0], float(g_meta["threshold"]))
    if valid.any():
        tile_T[valid] = _otsu_batch(win[valid], bins)[0]
    gy, gx = lay["gy"], lay["gx"]
    tmap = _interp_to_image(tile_T.reshape(gy, gx), lay) - np.float32(C)
    out = np.where(img > tmap, 255, 0).astype(np.uint8)
    meta = _local_meta("otsu_local", lay, valid, [tmap], min_std, C, g_meta["threshold"])
    meta["bins"] = bins
    meta["diagnostics"] = {"threshold_map": tmap, "tile_thresholds": tile_T.reshape(gy, gx),
                           "tile_valid": valid.reshape(gy, gx)}
    return out, meta
