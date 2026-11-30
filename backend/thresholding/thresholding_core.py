"""Stateless NumPy-only thresholding core. Every method in a Global and a Local version:
optimal, Otsu, spectral (multi-level), adaptive (mean / Gaussian); entry point: threshold_image."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np


def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Any HxW / HxWx3 / HxWx4 array (uint8, float in [0,1] or [0,255], bool) -> HxW uint8 grayscale."""
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3] if a.shape[2] >= 3 else a[..., :1]
        if a.shape[2] == 3:
            a = a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])   # ITU-R 601 luma
        else:
            a = a[..., 0]
    elif a.ndim != 2:
        raise ValueError(f"Expected a 2-D or 3-D image array, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.bool_:
        return a.astype(np.uint8) * 255
    a = a.astype(np.float64)
    if a.size and a.min() >= 0.0 and a.max() <= 1.0:
        a = a * 255.0
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _hist256(img: np.ndarray) -> np.ndarray:
    """256-bin histogram of a uint8 image (float64 counts)."""
    return np.bincount(img.ravel(), minlength=256).astype(np.float64)


def _fold_hists(hists: np.ndarray, bins: int) -> np.ndarray:
    """Re-bin (N, 256) histograms into (N, bins) equal-width bins (bin of level v = v*bins//256)."""
    if bins == 256:
        return hists
    fold = np.zeros((256, bins))
    fold[np.arange(256), (np.arange(256) * bins) // 256] = 1.0
    return hists @ fold


def _edge_to_threshold(edge: Any, bins: int) -> np.ndarray:
    """Bin boundary b (classes are bins < b and bins >= b) -> highest intensity of the lower class.
    Equals b-1 for bins=256; uses ceil(b*256/bins)-1 otherwise."""
    edge = np.asarray(edge, dtype=np.int64)
    return -((-edge * 256) // bins) - 1


def _interp_axis(centres: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear-interpolation indices/weights of pixel positions 0..n-1 between sorted sample centres
    (clamped to the first / last centre outside the sampled range)."""
    g = len(centres)
    if g == 1:
        z = np.zeros(n, dtype=np.int64)
        return z, z, np.zeros(n)
    pos = np.arange(n, dtype=np.float64)
    i1 = np.clip(np.searchsorted(centres, pos, side="right"), 1, g - 1)
    i0 = i1 - 1
    t = np.clip((pos - centres[i0]) / (centres[i1] - centres[i0]), 0.0, 1.0)
    return i0, i1, t


def _tile_layout(H: int, W: int, window: int, overlap: float) -> Dict[str, Any]:
    """Tile geometry. The image is cut into square cells of `s` px; a tile window spans `m x m` cells,
    one tile per cell position, so neighbouring windows share a fraction 1 - 1/m (overlap is quantized
    to m = round(1/(1-overlap)); cells are kept >= 8 px). Border windows are clipped to the image."""
    window = int(max(8, window))
    ov = float(np.clip(overlap, 0.0, 0.9))
    m = max(1, int(round(1.0 / (1.0 - ov))))
    m = min(m, max(1, window // 8))
    s = max(1, int(round(window / m)))

    def axis(n: int) -> Dict[str, Any]:
        g = -(-n // s)
        idx = np.arange(g)
        lo = np.clip(idx - (m - 1) // 2, 0, g - 1)                 # first / last cell of each window
        hi = np.clip(idx - (m - 1) // 2 + m - 1, 0, g - 1)
        p0, p1 = lo * s, np.minimum((hi + 1) * s, n)              # pixel range [p0, p1)
        centre = (p0 + p1 - 1) / 2.0                              # strictly increasing
        return dict(g=g, lo=lo, hi=hi, p0=p0, p1=p1, interp=_interp_axis(centre, n))

    ay, ax = axis(H), axis(W)
    return {"window": window, "m": m, "s": s, "gy": ay["g"], "gx": ax["g"],
            "lo_y": ay["lo"], "hi_y": ay["hi"], "lo_x": ax["lo"], "hi_x": ax["hi"],
            "y0": ay["p0"], "y1": ay["p1"], "x0": ax["p0"], "x1": ax["p1"],
            "ly": ay["interp"], "lx": ax["interp"]}


def _interp_to_image(grid: np.ndarray, lay: Dict[str, Any]) -> np.ndarray:
    """(gy, gx) per-tile values -> (H, W) float32 map, bilinear between tile centres (separable)."""
    y0, y1, ty = lay["ly"]
    x0, x1, tx = lay["lx"]
    rows = grid[y0] * (1.0 - ty)[:, None] + grid[y1] * ty[:, None]          # (H, gx)
    return (rows[:, x0] * (1.0 - tx)[None, :] + rows[:, x1] * tx[None, :]).astype(np.float32)


def _tile_histograms(img: np.ndarray, lay: Dict[str, Any]) -> np.ndarray:
    """Histograms of every tile window at once -> (gy*gx, 256) float64, row-major tile order."""
    H, W = img.shape
    s, gy, gx = lay["s"], lay["gy"], lay["gx"]
    cell_id = (np.arange(H) // s)[:, None] * gx + (np.arange(W) // s)[None, :]
    cells = np.bincount((cell_id * 256 + img).ravel(), minlength=gy * gx * 256)
    cells = cells.astype(np.int32).reshape(gy, gx, 256)
    cy = np.zeros((gy + 1, gx, 256), np.int32)                                # 2-D prefix sums over cells
    np.cumsum(cells, axis=0, dtype=np.int32, out=cy[1:])
    rows = cy[lay["hi_y"] + 1] - cy[lay["lo_y"]]
    cx = np.zeros((gy, gx + 1, 256), np.int32)
    np.cumsum(rows, axis=1, dtype=np.int32, out=cx[:, 1:])
    win = cx[:, lay["hi_x"] + 1] - cx[:, lay["lo_x"]]
    return win.reshape(gy * gx, 256).astype(np.float64)


def _hist_std(hists: np.ndarray) -> np.ndarray:
    """Intensity standard deviation of each (N, 256) histogram."""
    lv = np.arange(256, dtype=np.float64)
    n = np.maximum(hists.sum(axis=1), 1.0)
    mean = hists @ lv / n
    return np.sqrt(np.maximum(hists @ (lv ** 2) / n - mean ** 2, 0.0))


def _tile_setup(img: np.ndarray, window: int, overlap: float,
                min_std: float) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """-> (layout, tile histograms (N, 256), valid (N,) bool). Tiles with std < min_std are invalid."""
    lay = _tile_layout(img.shape[0], img.shape[1], window, overlap)
    win = _tile_histograms(img, lay)
    return lay, win, _hist_std(win) >= float(min_std)


def _local_meta(method: str, lay: Dict[str, Any], valid: np.ndarray, maps: List[np.ndarray],
                min_std: float, C: float, global_thr: Any) -> Dict[str, Any]:
    """Metadata common to every tile-based local method."""
    nan = float("nan")
    return {"method": method, "mode": "local", "window": int(lay["window"]),
            "window_effective": int(lay["m"] * lay["s"]), "stride": int(lay["s"]),
            "overlap_effective": float(1.0 - 1.0 / lay["m"]), "tiles": [int(lay["gy"]), int(lay["gx"])],
            "n_tiles": int(lay["gy"] * lay["gx"]), "fallback_tiles": int((~valid).sum()),
            "min_std": float(min_std), "C": float(C), "global_fallback": global_thr,
            "threshold_min": min(float(m.min()) for m in maps) if maps else nan,
            "threshold_mean": float(np.mean([m.mean() for m in maps])) if maps else nan,
            "threshold_max": max(float(m.max()) for m in maps) if maps else nan}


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


def _render_classes(img: np.ndarray, labels: np.ndarray, K: int, output: str) -> Tuple[np.ndarray, np.ndarray]:
    """Integer label image -> (uint8 image per `output`, class means)."""
    counts = np.bincount(labels.ravel(), minlength=K).astype(np.float64)
    sums = np.bincount(labels.ravel(), weights=img.ravel().astype(np.float64), minlength=K)
    means = sums / np.maximum(counts, 1.0)
    if output == "means":
        out = np.rint(means)[labels].astype(np.uint8)
    else:
        out = np.rint(np.arange(K) * (255.0 / (K - 1)))[labels].astype(np.uint8)
    return out, means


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


def _gaussian_kernel_1d(size: int, sigma: float = 0.0) -> Tuple[np.ndarray, float]:
    """Normalized 1-D Gaussian. sigma <= 0 reproduces OpenCV's getGaussianKernel defaults."""
    small = {3: [0.25, 0.5, 0.25], 5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
             7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}
    if sigma <= 0:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
        if size in small:
            return np.array(small[size], dtype=np.float32), float(sigma)
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return (g / g.sum()).astype(np.float32), float(sigma)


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


def threshold_image(img: np.ndarray, method: str, mode: str = "global", **params: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Dispatch to the core function for (method, mode).

    method: "optimal" | "otsu" | "spectral" | "adaptive";  mode: "global" | "local".
    Keyword parameters not accepted by the selected function are ignored.
    Example: threshold_image(img, "otsu", "local", window=64, overlap=0.5, min_std=8)
    """
    table: Dict[str, Tuple[Callable, Callable]] = {
        "optimal": (optimal_threshold, optimal_threshold_local),
        "otsu": (otsu_threshold, otsu_threshold_local),
        "spectral": (spectral_threshold, spectral_threshold_local),
        "adaptive": (adaptive_threshold_global, adaptive_threshold_local),
    }
    if method not in table:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(table)}")
    if mode not in ("global", "local"):
        raise ValueError(f"unknown mode {mode!r}; choose 'global' or 'local'")
    fn = table[method][1 if mode == "local" else 0]
    accepted = inspect.signature(fn).parameters
    return fn(img, **{k: v for k, v in params.items() if k in accepted})
