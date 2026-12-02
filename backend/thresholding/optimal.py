"""Global and local intermeans thresholding."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .common import _hist256, _interp_to_image, _local_meta, _tile_setup, to_gray_uint8


def _intermeans_batch(hists: np.ndarray, init_mode: str = "mean", init_value: float = 128.0,
                      tol: float = 0.5, max_iter: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intermeans iteration on N histograms (N, 256) at once.
    Returns (T (N,), trajectory (n_pass + 1, N), iterations (N,), converged (N,))."""
    N = hists.shape[0]
    levels = np.arange(256, dtype=np.float64)
    total = hists.sum(axis=1)
    c_n, c_m = np.cumsum(hists, axis=1), np.cumsum(hists * levels, axis=1)   # cumulative counts / sums
    c_m_tot = c_m[:, -1]
    mu = c_m_tot / np.maximum(total, 1.0)

    if init_mode == "mean":
        T = mu.copy()
    elif init_mode == "median":
        T = (c_n < (total / 2.0)[:, None]).sum(axis=1).astype(np.float64)
    elif init_mode == "midpoint":                                 # (min + max) / 2
        nz = hists > 0
        T = 0.5 * (np.argmax(nz, axis=1) + 255 - np.argmax(nz[:, ::-1], axis=1)).astype(np.float64)
    elif init_mode == "manual":
        T = np.full(N, float(init_value))
    else:
        raise ValueError(f"unknown init_mode {init_mode!r}")

    rows = np.arange(N)
    traj = [T.copy()]
    active = np.ones(N, dtype=bool)
    iters = np.zeros(N, dtype=np.int64)
    converged = np.zeros(N, dtype=bool)
    for _ in range(int(max_iter)):
        if not active.any():
            break
        k = np.clip(np.floor(T), 0, 255).astype(np.int64)         # levels <= floor(T) form class 1
        w1 = c_n[rows, k]
        w2 = total - w1
        m1 = c_m[rows, k]
        ok = (w1 > 0) & (w2 > 0)                                  # empty class (bad T0): re-seed with the mean
        T_new = np.where(ok, 0.5 * (m1 / np.where(ok, w1, 1.0) + (c_m_tot - m1) / np.where(ok, w2, 1.0)), mu)
        T_new = np.where(active, T_new, T)                        # converged tiles stay frozen
        done = active & (np.abs(T_new - T) < tol)
        iters += active
        T = T_new
        converged |= done
        active &= ~done
        traj.append(T.copy())
    return T, np.array(traj), iters, converged


def optimal_threshold(img: np.ndarray, init_mode: str = "mean", init_value: float = 128.0,
                      tol: float = 0.5, max_iter: int = 100) -> Tuple[np.ndarray, Dict[str, Any]]:
    """GLOBAL iterative optimal (intermeans) threshold.

    init_mode: "mean" | "median" | "midpoint" ((min+max)/2) | "manual" (uses init_value).
    Returns (binary uint8 image: 255 where img > T, metadata).
    """
    img = to_gray_uint8(img)
    T, traj, iters, conv = _intermeans_batch(_hist256(img)[None, :], init_mode, init_value, tol, max_iter)
    T = float(T[0])
    history: List[float] = [float(v) for v in traj[: int(iters[0]) + 1, 0]]
    out = np.where(img > T, 255, 0).astype(np.uint8)
    meta: Dict[str, Any] = {"method": "optimal_iterative", "mode": "global", "threshold": T,
                            "init_value": history[0], "iterations": int(iters[0]), "converged": bool(conv[0]),
                            "tol": float(tol), "history": history}
    return out, meta


def optimal_threshold_local(img: np.ndarray, window: int = 64, overlap: float = 0.5, init_mode: str = "mean",
                            init_value: float = 128.0, tol: float = 0.5, max_iter: int = 100,
                            min_std: float = 8.0, C: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """LOCAL optimal threshold: the intermeans iteration of `optimal_threshold` on every overlapping tile,
    per-tile T bilinearly interpolated into a smooth map T(x, y); out = 255 where img > T(x, y) - C.

    window: tile side in px. overlap: fraction shared by neighbouring tiles (quantized to 1 - 1/m).
    min_std: tiles with intensity std below this use the global T. C: bias subtracted from the map (0 = exact).
    """
    img = to_gray_uint8(img)
    lay, win, valid = _tile_setup(img, window, overlap, min_std)
    _, g_meta = optimal_threshold(img, init_mode, init_value, tol, max_iter)
    tile_T = np.full(win.shape[0], g_meta["threshold"])
    tile_iters = np.zeros(win.shape[0], dtype=np.int64)
    if valid.any():
        T, _, it, _ = _intermeans_batch(win[valid], init_mode, init_value, tol, max_iter)
        tile_T[valid], tile_iters[valid] = T, it
    gy, gx = lay["gy"], lay["gx"]
    tmap = _interp_to_image(tile_T.reshape(gy, gx), lay) - np.float32(C)
    out = np.where(img > tmap, 255, 0).astype(np.uint8)
    meta = _local_meta("optimal_iterative_local", lay, valid, [tmap], min_std, C, g_meta["threshold"])
    meta["mean_iterations"] = float(tile_iters[valid].mean()) if valid.any() else 0.0
    meta["diagnostics"] = {"threshold_map": tmap, "tile_thresholds": tile_T.reshape(gy, gx),
                           "tile_valid": valid.reshape(gy, gx)}
    return out, meta
