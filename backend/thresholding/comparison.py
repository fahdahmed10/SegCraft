"""Benchmark and library-comparison engine extracted verbatim from Cells 1D and 6A."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage import filters as skf

from .adaptive import adaptive_threshold_global, adaptive_threshold_local
from .common import _interp_to_image, _tile_layout
from .optimal import optimal_threshold, optimal_threshold_local
from .otsu import otsu_threshold, otsu_threshold_local
from .spectral import spectral_threshold, spectral_threshold_local


def time_call(fn, *args, repeats: int = 1, **kwargs):
    """Run fn `repeats` times; return (last_result, best_time_in_ms)."""
    best, result = float("inf"), None
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return result, best


def _agreement(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(% identical pixels, mean per-class IoU in %) between two integer label images."""
    a, b = a.ravel(), b.ravel()
    ious = []
    for c in np.union1d(np.unique(a), np.unique(b)):
        ma, mb = a == c, b == c
        ious.append((ma & mb).sum() / max((ma | mb).sum(), 1))
    return float(np.mean(a == b) * 100.0), float(np.mean(ious) * 100.0)


def _fmt(values) -> str:
    if values is None:
        return "n/a"
    vals = np.atleast_1d(np.asarray(values, dtype=float))
    return "[" + ", ".join(f"{v:g}" if float(v).is_integer() else f"{v:.2f}" for v in vals) + "]"


def _tile_txt(grid: np.ndarray, valid: np.ndarray) -> str:
    """Mean per-tile threshold(s) over the tiles that really ran the algorithm."""
    g = np.asarray(grid, dtype=float).reshape(valid.size, -1)
    return "tile T " + _fmt(g[valid].mean(axis=0) if valid.any() else None) + f" ({int(valid.sum())}/{valid.size} tiles)"


def _lib_tile_grid(img: np.ndarray, lay: Dict[str, Any], valid: np.ndarray, thr_fn, fallback) -> np.ndarray:
    """Library threshold(s) for every valid tile window (Python loop) -> (N, n_out). Invalid tiles use `fallback`."""
    gx = lay["gx"]
    fallback = np.atleast_1d(np.asarray(fallback, dtype=float))
    grid = np.tile(fallback, (valid.size, 1))
    for n in np.flatnonzero(valid):
        ty, tx = divmod(int(n), gx)
        tile = img[lay["y0"][ty]:lay["y1"][ty], lay["x0"][tx]:lay["x1"][tx]]
        try:
            grid[n] = np.atleast_1d(thr_fn(tile))
        except ValueError:                                           # e.g. tile has fewer distinct values than classes
            pass
    return grid


def _lib_local_result(img: np.ndarray, lay: Dict[str, Any], grid: np.ndarray, C: float = 0.0) -> np.ndarray:
    """Per-tile library thresholds -> interpolated maps (same step as the custom code) -> integer labels."""
    labels = np.zeros(img.shape, np.uint8)
    for i in range(grid.shape[1]):
        labels += (img > _interp_to_image(grid[:, i].reshape(lay["gy"], lay["gx"]), lay) - np.float32(C))
    return labels


def run_comparison(img: np.ndarray, n_classes: int, window: int, overlap: float, min_std: float,
                   adaptive_window: int, C: float, method: str, local_bins: int, repeats: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    H, W = img.shape

    def add(family, mode, tag, lib, note, custom, lib_res, thr_c, thr_l, ms_c, ms_l):
        agree, miou = _agreement(custom["labels"], lib_res["labels"])
        rows.append(dict(family=family, mode=mode, tag=tag, name=f"{family} · {mode}", lib=lib, note=note,
                         c_img=custom["img"], l_img=lib_res["img"], c_lab=custom["labels"], l_lab=lib_res["labels"],
                         thr_c=thr_c, thr_l=thr_l, ms_c=ms_c, ms_l=ms_l, agree=agree, miou=miou))

    def binary(o):
        return {"img": o, "labels": (o > 0).astype(np.uint8)}

    def from_labels(lab, K=2):
        return {"img": np.rint(lab * (255.0 / max(K - 1, 1))).astype(np.uint8), "labels": lab}

    lay = _tile_layout(H, W, int(window), float(overlap))
    NOTE_TILE = "No library tiling: library threshold per tile in a Python loop + same interpolation"

    # 1 · Optimal ---------------------------------------------------------------------------------
    (o, m), ms_c = time_call(optimal_threshold, img, tol=1e-3, max_iter=200, repeats=repeats)
    t_lib, ms_l = time_call(skf.threshold_isodata, img, repeats=repeats)
    lab = (img > t_lib).astype(np.uint8)
    add("Optimal", "Global", "Optimal G vs isodata", "skimage.threshold_isodata",
        "No OpenCV equivalent; ISODATA = same intermeans iteration",
        binary(o), from_labels(lab), _fmt(m["threshold"]), _fmt(t_lib), ms_c, ms_l)

    (o, m), ms_c = time_call(optimal_threshold_local, img, window=int(window), overlap=float(overlap), tol=1e-3,
                             max_iter=200, min_std=float(min_std), repeats=repeats)
    valid = m["diagnostics"]["tile_valid"].ravel()
    fb = skf.threshold_isodata(img)
    (grid, lab), ms_l = time_call(lambda: (lambda g: (g, _lib_local_result(img, lay, g)))(
        _lib_tile_grid(img, lay, valid, lambda t: [skf.threshold_isodata(t)], fb)), repeats=repeats)
    add("Optimal", "Local", "Optimal L vs isodata/tile", "skimage.threshold_isodata per tile", NOTE_TILE,
        binary(o), from_labels(lab), _tile_txt(m["diagnostics"]["tile_thresholds"], valid), _tile_txt(grid, valid),
        ms_c, ms_l)

    # 2 · Otsu --------------------------------------------------------------------------------------
    (o_g, m_g), ms_g = time_call(otsu_threshold, img, repeats=repeats)
    (t_cv, d), ms_l = time_call(cv2.threshold, img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU, repeats=repeats)
    add("Otsu", "Global", "Otsu G vs OpenCV", "cv2.threshold(OTSU)", "Direct equivalent",
        binary(o_g), binary(d), _fmt(m_g["threshold"]), _fmt(t_cv), ms_g, ms_l)
    t_sk, ms_l = time_call(skf.threshold_otsu, img, repeats=repeats)
    add("Otsu", "Global", "Otsu G vs skimage", "skimage.threshold_otsu", "Direct equivalent",
        binary(o_g), from_labels((img > t_sk).astype(np.uint8)), _fmt(m_g["threshold"]), _fmt(t_sk), ms_g, ms_l)

    (o_l, m_l), ms_loc = time_call(otsu_threshold_local, img, window=int(window), overlap=float(overlap),
                                   min_std=float(min_std), repeats=repeats)
    valid = m_l["diagnostics"]["tile_valid"].ravel()
    cv_otsu = lambda t: cv2.threshold(t, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    (grid, lab), ms_l = time_call(lambda: (lambda g: (g, _lib_local_result(img, lay, g)))(
        _lib_tile_grid(img, lay, valid, cv_otsu, t_cv)), repeats=repeats)
    add("Otsu", "Local", "Otsu L vs OpenCV/tile", "cv2.threshold(OTSU) per tile", NOTE_TILE,
        binary(o_l), from_labels(lab), _tile_txt(m_l["diagnostics"]["tile_thresholds"], valid), _tile_txt(grid, valid),
        ms_loc, ms_l)
    (grid, lab), ms_l = time_call(lambda: (lambda g: (g, _lib_local_result(img, lay, g)))(
        _lib_tile_grid(img, lay, valid, lambda t: [skf.threshold_otsu(t)], t_sk)), repeats=repeats)
    add("Otsu", "Local", "Otsu L vs skimage/tile", "skimage.threshold_otsu per tile", NOTE_TILE,
        binary(o_l), from_labels(lab), _tile_txt(m_l["diagnostics"]["tile_thresholds"], valid), _tile_txt(grid, valid),
        ms_loc, ms_l)

    # 3 · Spectral ----------------------------------------------------------------------------------
    (o, m), ms_c = time_call(spectral_threshold, img, n_classes=int(n_classes), repeats=repeats)
    K = m["n_classes"]
    try:
        thr_l, ms_l = time_call(skf.threshold_multiotsu, img, classes=int(n_classes), nbins=256, repeats=1)
        lab_l = np.digitize(img, bins=thr_l).astype(np.uint8)
        thr_l_txt = _fmt(thr_l)
    except ValueError:
        lab_l, ms_l, thr_l_txt = np.zeros_like(img), float("nan"), "n/a"
    add("Spectral", "Global", "Spectral G vs multiotsu", "skimage.threshold_multiotsu",
        "No OpenCV equivalent. Same thresholds; skimage digitize puts pixels == T in the upper class "
        "(digitize(right=True) = 100%). Library timed once (exponential in k)",
        {"img": o, "labels": m["diagnostics"]["labels"]}, from_labels(lab_l, int(n_classes)),
        _fmt(m["thresholds"]), thr_l_txt, ms_c, ms_l)

    (o, m), ms_c = time_call(spectral_threshold_local, img, n_classes=int(n_classes), window=int(window),
                             overlap=float(overlap), bins=int(local_bins), min_std=float(min_std), repeats=repeats)
    K = m["n_classes"]
    valid = m["diagnostics"]["tile_valid"].ravel()
    try:
        fb = skf.threshold_multiotsu(img, classes=K, nbins=int(local_bins))
        (grid, lab), ms_l = time_call(lambda: (lambda g: (g, _lib_local_result(img, lay, g)))(
            _lib_tile_grid(img, lay, valid, lambda t: skf.threshold_multiotsu(t, classes=K, nbins=int(local_bins)), fb)),
            repeats=1)
        lib_txt = _tile_txt(grid, valid)
    except ValueError:
        lab, ms_l, lib_txt = np.zeros_like(img), float("nan"), "n/a"
    add("Spectral", "Local", "Spectral L vs multiotsu/tile", "skimage.threshold_multiotsu per tile",
        NOTE_TILE + "; skimage bins by the tile's own min-max range, so thresholds can differ by a bin. Library timed once",
        {"img": o, "labels": m["diagnostics"]["labels"]}, from_labels(lab, K),
        _tile_txt(m["diagnostics"]["tile_thresholds"], valid), lib_txt, ms_c, ms_l)

    # 4 · Adaptive ----------------------------------------------------------------------------------
    (o_g, m_g), ms_g = time_call(adaptive_threshold_global, img, C=float(C), method=method, repeats=repeats)

    def cv_global():
        f = img.astype(np.float64)
        if method == "mean":
            stat = cv2.mean(img)[0]
        else:
            ky = cv2.getGaussianKernel(H, (H - 1) / 6.0, cv2.CV_64F)
            kx = cv2.getGaussianKernel(W, (W - 1) / 6.0, cv2.CV_64F)
            stat = float(ky[:, 0] @ f @ kx[:, 0])
        return stat - float(C), cv2.threshold(img, stat - float(C), 255, cv2.THRESH_BINARY)[1]

    (t_ref, d), ms_l = time_call(cv_global, repeats=repeats)
    add("Adaptive", "Global", "Adaptive G vs OpenCV", "cv2.mean / getGaussianKernel + cv2.threshold",
        "Reference assembled from OpenCV parts (no one-call equivalent)",
        binary(o_g), binary(d), _fmt(m_g["threshold"]), _fmt(t_ref), ms_g, ms_l)

    (o_l, m_l), ms_loc = time_call(adaptive_threshold_local, img, window=int(adaptive_window), C=float(C),
                                   method=method, repeats=repeats)
    code_cv = cv2.ADAPTIVE_THRESH_MEAN_C if method == "mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    d, ms_l = time_call(cv2.adaptiveThreshold, img, 255, code_cv, cv2.THRESH_BINARY, int(m_l["window"]), float(C),
                        repeats=repeats)
    add("Adaptive", "Local", "Adaptive L vs OpenCV", "cv2.adaptiveThreshold",
        "Direct equivalent. OpenCV rounds the local mean to integers, so a few % of flat/noisy pixels flip; map not exposed",
        binary(o_l), binary(d), f"mean T(x,y) = {m_l['threshold_mean']:.1f}", "n/a", ms_loc, ms_l)

    sig = (int(m_l["window"]) - 1) / 6.0
    (o, m), ms_c = time_call(adaptive_threshold_local, img, window=int(adaptive_window), C=float(C), method=method,
                             sigma=sig, pad_mode="reflect", repeats=repeats)
    tmap, ms_l = time_call(skf.threshold_local, img, block_size=int(m_l["window"]), method=method, offset=float(C),
                           repeats=repeats)
    add("Adaptive", "Local", "Adaptive L vs skimage", "skimage.threshold_local",
        "Direct equivalent (sigma=(w-1)/6, reflect border)",
        binary(o), from_labels((img > tmap).astype(np.uint8)), f"mean T(x,y) = {m['threshold_mean']:.1f}",
        f"mean T(x,y) = {float(tmap.mean()):.1f}", ms_c, ms_l)
    return rows
