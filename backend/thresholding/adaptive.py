"""Global and local adaptive mean/Gaussian thresholding."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .common import _gaussian_kernel_1d, to_gray_uint8


def adaptive_threshold_global(img: np.ndarray, C: float = 5.0, method: str = "mean",
                              sigma: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """GLOBAL adaptive-statistic threshold: one window covering the whole image, out = 255 where img > stat - C.

    method: "mean" (arithmetic mean) | "gaussian" (Gaussian-weighted mean, weights centred on the image,
    separable, sigma <= 0 -> (n - 1) / 6 per axis, i.e. the whole image is the +-3 sigma window).
    """
    img = to_gray_uint8(img)
    H, W = img.shape
    f = img.astype(np.float64)
    sig = None
    if method == "mean":
        stat = float(f.mean())
    elif method == "gaussian":
        sy, sx = ((H - 1) / 6.0, (W - 1) / 6.0) if sigma <= 0 else (float(sigma), float(sigma))
        wy = np.exp(-0.5 * ((np.arange(H) - (H - 1) / 2.0) / max(sy, 1e-6)) ** 2)
        wx = np.exp(-0.5 * ((np.arange(W) - (W - 1) / 2.0) / max(sx, 1e-6)) ** 2)
        stat = float(wy @ f @ wx / (wy.sum() * wx.sum()))
        sig = [float(sy), float(sx)]
    else:
        raise ValueError(f"unknown method {method!r}")
    T = stat - float(C)
    out = np.where(img > T, 255, 0).astype(np.uint8)
    meta: Dict[str, Any] = {"method": f"adaptive_global_{method}", "mode": "global", "threshold": float(T),
                            "statistic": stat, "C": float(C), "sigma": sig}
    return out, meta


def adaptive_threshold_local(img: np.ndarray, window: int = 31, C: float = 5.0, method: str = "mean",
                             sigma: float = 0.0, pad_mode: str = "edge") -> Tuple[np.ndarray, Dict[str, Any]]:
    """LOCAL adaptive threshold (per-pixel sliding window): out = 255 where img > (local weighted mean - C).

    window: odd neighborhood size (forced odd, >= 3). method: "mean" | "gaussian".
    sigma: Gaussian sigma (<= 0 -> automatic). pad_mode: np.pad mode, e.g. "edge" | "reflect".
    """
    img = to_gray_uint8(img)
    H, W = img.shape
    k = max(3, int(window))
    k += 1 - k % 2                                                # force odd
    r = k // 2
    padded = np.pad(img, r, mode=pad_mode)                       # (H+2r, W+2r)

    sigma_used = None
    if method == "mean":
        ii = np.zeros((H + k, W + k), dtype=np.float64)          # integral image
        ii[1:, 1:] = padded.cumsum(0, dtype=np.float64).cumsum(1)
        local = (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / float(k * k)
    elif method == "gaussian":
        g, sigma_used = _gaussian_kernel_1d(k, float(sigma))
        pf = padded.astype(np.float32)
        tmp = np.zeros((H + 2 * r, W), dtype=np.float32)         # horizontal pass
        for j in range(k):
            tmp += g[j] * pf[:, j:j + W]
        local = np.zeros((H, W), dtype=np.float32)               # vertical pass
        for i in range(k):
            local += g[i] * tmp[i:i + H, :]
    else:
        raise ValueError(f"unknown method {method!r}")

    thr_map = local - float(C)
    out = np.where(img > thr_map, 255, 0).astype(np.uint8)
    meta: Dict[str, Any] = {
        "method": f"adaptive_local_{method}", "mode": "local", "window": k, "C": float(C), "sigma": sigma_used,
        "pad_mode": pad_mode,
        "threshold_min": float(thr_map.min()), "threshold_mean": float(thr_map.mean()),
        "threshold_max": float(thr_map.max()),
        "diagnostics": {"threshold_map": thr_map},
    }
    return out, meta
