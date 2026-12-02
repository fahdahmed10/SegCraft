"""Shared helpers for thresholding algorithms."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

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
