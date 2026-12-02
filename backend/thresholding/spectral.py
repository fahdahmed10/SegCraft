"""Global and local multi-level Otsu thresholding."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .common import (_edge_to_threshold, _fold_hists, _hist256, _interp_to_image,
                     _local_meta, _render_classes, _tile_setup, to_gray_uint8)


def _multiotsu_bounds(hists: np.ndarray, K: int, mem_budget: float = 3.0e7) -> Tuple[np.ndarray, np.ndarray]:
    """Exact multi-level Otsu on N histograms (N, bins) at once (dynamic programming, tiles processed in
    memory-bounded batches). Every histogram needs >= K populated bins.
    Returns (bounds (N, K-1) bin boundaries ascending, between-class variance (N,))."""
    N, bins = hists.shape
    p_all = hists / np.maximum(hists.sum(axis=1, keepdims=True), 1.0)
    P_all = np.concatenate((np.zeros((N, 1)), np.cumsum(p_all, axis=1)), axis=1)                  # mass of bins < j
    S_all = np.concatenate((np.zeros((N, 1)), np.cumsum(p_all * np.arange(bins), axis=1)), axis=1)
    bounds = np.empty((N, K - 1), dtype=np.int64)
    between = np.empty(N)
    chunk = max(1, int(mem_budget // (8.0 * 4 * (bins + 1) ** 2)))
    for a in range(0, N, chunk):
        P, S = P_all[a:a + chunk], S_all[a:a + chunk]
        n = P.shape[0]
        W = P[:, None, :] - P[:, :, None]                       # class mass for boundaries (i, j)
        M = S[:, None, :] - S[:, :, None]
        score = np.full(W.shape, -np.inf)
        np.divide(M * M, W, out=score, where=W > 1e-12)         # also enforces j > i and non-empty class
        dp = score[:, 0, :].copy()                              # best score using 1 class on [0, j)
        back: List[np.ndarray] = []
        for _ in range(2, K + 1):
            cand = dp[:, :, None] + score                       # cand[n, i, j] = dp[n, i] + class [i, j)
            arg = np.argmax(cand, axis=1)
            dp = np.take_along_axis(cand, arg[:, None, :], axis=1)[:, 0, :]
            back.append(arg)
        j, rows, found = np.full(n, bins), np.arange(n), []
        for arg in reversed(back):
            j = arg[rows, j]
            found.append(j)
        bounds[a:a + n] = np.stack(found[::-1], axis=1)
        between[a:a + n] = dp[:, bins] - S[:, -1] ** 2
    return bounds, between


def spectral_threshold(img: np.ndarray, n_classes: int = 3, bins: int = 256,
                       output: str = "levels") -> Tuple[np.ndarray, Dict[str, Any]]:
    """GLOBAL exact multi-level Otsu (n_classes >= 2) via dynamic programming.

    output: "levels" (class i -> evenly spaced gray) or "means" (class i -> its mean intensity).
    Returns (uint8 label-image rendered per `output`, metadata). Integer labels are in
    meta["diagnostics"]["labels"].
    """
    img = to_gray_uint8(img)
    bins = int(np.clip(bins, 2, 256))
    hist256 = _hist256(img)
    hist = _fold_hists(hist256[None, :], bins)
    populated = int(np.count_nonzero(hist))
    if populated < 2:                                            # constant image: nothing to split
        labels = np.zeros(img.shape, np.uint8)
        return np.zeros(img.shape, np.uint8), {"method": "spectral", "mode": "global", "thresholds": [],
                                                "n_classes": 1, "requested_classes": int(n_classes),
                                                "bins": bins, "between_class_variance": 0.0, "separability": 0.0,
                                                "class_means": [float(img.flat[0])],
                                                "diagnostics": {"labels": labels}}
    K = int(max(2, min(int(n_classes), populated)))
    bounds, between = _multiotsu_bounds(hist, K)
    thr = _edge_to_threshold(bounds[0], bins)                    # intensity thresholds (K-1)
    levels = np.arange(256)
    lut = np.searchsorted(thr, levels, side="left")              # class of each gray level
    labels = lut[img].astype(np.uint8)
    out, means = _render_classes(img, labels, K, output)

    p = hist[0] / hist[0].sum()
    sigma_total = float(np.sum(p * (np.arange(bins) - np.sum(p * np.arange(bins))) ** 2))
    between = float(between[0])
    meta: Dict[str, Any] = {
        "method": "spectral", "mode": "global", "thresholds": [int(t) for t in thr], "n_classes": K,
        "requested_classes": int(n_classes), "bins": bins, "between_class_variance": between,
        "separability": between / sigma_total if sigma_total > 0 else 0.0,
        "class_means": [float(m) for m in means],
        "diagnostics": {"labels": labels},
    }
    return out, meta


def spectral_threshold_local(img: np.ndarray, n_classes: int = 3, window: int = 64, overlap: float = 0.5,
                             bins: int = 64, min_std: float = 8.0, C: float = 0.0,
                             output: str = "levels") -> Tuple[np.ndarray, Dict[str, Any]]:
    """LOCAL multi-level Otsu: the DP of `spectral_threshold` on every overlapping tile; each of the
    k-1 thresholds is interpolated into its own smooth map T_i(x, y); label = #{i : img > T_i(x, y) - C}.

    window / overlap / min_std / C: as in `otsu_threshold_local`. Tiles with fewer than k populated bins
    also fall back to the global thresholds. bins: histogram bins per tile (cost grows with bins^2).
    output: "levels" | "means" (class means over the whole image).
    """
    img = to_gray_uint8(img)
    bins = int(np.clip(bins, 2, 256))
    g_out, g_meta = spectral_threshold(img, n_classes, bins, output)
    K = g_meta["n_classes"]
    lay, win, valid = _tile_setup(img, window, overlap, min_std)
    gy, gx = lay["gy"], lay["gx"]
    if K < 2:                                                    # constant image
        meta = _local_meta("spectral_local", lay, valid, [], min_std, C, [])
        meta.update({"thresholds": [], "n_classes": 1, "requested_classes": int(n_classes), "bins": bins,
                     "class_means": g_meta["class_means"],
                     "diagnostics": {"labels": np.zeros(img.shape, np.uint8), "threshold_maps": []}})
        return g_out, meta
    hf = _fold_hists(win, bins)
    valid = valid & ((hf > 0).sum(axis=1) >= K)
    tile_T = np.tile(np.asarray(g_meta["thresholds"], dtype=np.float64), (win.shape[0], 1))   # (N, K-1)
    if valid.any():
        bnd, _ = _multiotsu_bounds(hf[valid], K)
        tile_T[valid] = _edge_to_threshold(bnd, bins)
    maps = [_interp_to_image(tile_T[:, i].reshape(gy, gx), lay) - np.float32(C) for i in range(K - 1)]
    labels = np.zeros(img.shape, np.uint8)
    for tm in maps:
        labels += (img > tm)
    out, means = _render_classes(img, labels, K, output)
    meta = _local_meta("spectral_local", lay, valid, maps, min_std, C, list(g_meta["thresholds"]))
    meta.update({"n_classes": K, "requested_classes": int(n_classes), "bins": bins,
                 "class_means": [float(m) for m in means],
                 "thresholds": [float(np.mean(m)) for m in maps]})            # mean of each threshold map
    meta["diagnostics"] = {"labels": labels, "threshold_maps": maps, "threshold_map": maps[0],
                           "tile_thresholds": tile_T.reshape(gy, gx, K - 1), "tile_valid": valid.reshape(gy, gx)}
    return out, meta
