"""Memory-bounded Mean Shift segmentation."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from .common import validate_finite_features

_MAX_SEEDS = 4096
_MAX_ESTIMATED_WORK = 3_600_000_000


def _effective_seed_stride(height: int, width: int, seed_stride: int) -> int:
    def seed_count(stride: int) -> int:
        return int(np.ceil(height / stride) * np.ceil(width / stride))

    low = seed_stride
    if seed_count(low) <= _MAX_SEEDS:
        return low
    high = max(low + 1, int(np.ceil(np.sqrt((height * width) / _MAX_SEEDS))))
    while seed_count(high) > _MAX_SEEDS:
        high *= 2
    while low + 1 < high:
        middle = (low + high) // 2
        if seed_count(middle) <= _MAX_SEEDS:
            high = middle
        else:
            low = middle
    return high


def _merge_modes(
    centers_s: np.ndarray,
    centers_r: np.ndarray,
    radius_s: float,
    radius_r: float,
) -> tuple[np.ndarray, np.ndarray]:
    modes_s = np.empty_like(centers_s)
    modes_r = np.empty_like(centers_r)
    mode_count = 0
    radius_s2, radius_r2 = radius_s**2, radius_r**2
    for center_s, center_r in zip(centers_s, centers_r):
        if mode_count:
            delta_s = modes_s[:mode_count] - center_s
            delta_r = modes_r[:mode_count] - center_r
            close = (
                np.sum(delta_s * delta_s, axis=1) <= radius_s2
            ) & (np.sum(delta_r * delta_r, axis=1) <= radius_r2)
            if np.any(close):
                continue
        modes_s[mode_count] = center_s
        modes_r[mode_count] = center_r
        mode_count += 1
    return modes_s[:mode_count].copy(), modes_r[:mode_count].copy()


def mean_shift(
    feats: np.ndarray,
    is_grayscale: bool,
    gray_feature_type: str = "intensity_position",
    h_s: float = 8.0,
    h_r: float = 0.2,
    max_iter: int = 10,
    tol: float = 1e-3,
    seed_stride: int = 20,
    merge_radius_s: Optional[float] = None,
    merge_radius_r: Optional[float] = None,
) -> Dict[str, Any]:
    """Find spatial/range modes and assign pixels in bounded chunks."""
    values = np.asarray(feats, dtype=np.float64)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(
            f"Expected a non-empty feature map with shape (H, W, D), got {values.shape}."
        )
    if h_s <= 0 or h_r <= 0:
        raise ValueError("h_s and h_r must both be positive.")
    if max_iter < 1 or seed_stride < 1 or tol < 0:
        raise ValueError("max_iter and seed_stride must be positive; tol must be non-negative.")
    validate_finite_features(values)

    height, width = values.shape[:2]
    if is_grayscale:
        if gray_feature_type not in ("intensity_position", "only_intensity"):
            raise ValueError(f"Unknown gray_feature_type {gray_feature_type!r}.")
        appearance = values[..., :1]
    else:
        appearance = values[..., :3]
    channels = appearance.shape[-1]
    stride = _effective_seed_stride(height, width, seed_stride)
    y_seeds = np.arange(0, height, stride, dtype=np.float64)
    x_seeds = np.arange(0, width, stride, dtype=np.float64)
    seed_y, seed_x = np.meshgrid(y_seeds, x_seeds, indexing="ij")
    seeds_s = np.stack((seed_y.ravel(), seed_x.ravel()), axis=-1)
    grid_y, grid_x = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    coords = np.stack((grid_y, grid_x), axis=-1)
    coords_flat = coords.reshape(-1, 2)
    window_radius = int(np.ceil(2.0 * h_s))
    patch_area = min(height, 2 * window_radius + 2) * min(
        width, 2 * window_radius + 2
    )
    estimated_work = (
        len(seeds_s) * max_iter * patch_area
        + height * width * len(seeds_s)
    )
    if estimated_work > _MAX_ESTIMATED_WORK:
        raise ValueError(
            "Mean Shift settings exceed the safe work budget; increase seed_stride "
            "or reduce h_s/max_iter."
        )

    radius_s = 0.5 * h_s if merge_radius_s is None else merge_radius_s
    radius_r = 0.5 * h_r if merge_radius_r is None else merge_radius_r
    if radius_s < 0 or radius_r < 0:
        raise ValueError("Mode merge radii must be non-negative.")

    current_s = seeds_s.copy()
    current_r = appearance[
        seeds_s[:, 0].astype(np.intp), seeds_s[:, 1].astype(np.intp)
    ].copy()

    inv_2hs2 = 1.0 / (2.0 * h_s**2)
    inv_2hr2 = 1.0 / (2.0 * h_r**2)
    max_iterations_used = 0
    for seed_index in range(len(seeds_s)):
        sy, sx = current_s[seed_index]
        sr = current_r[seed_index]
        seed_iterations = 0
        for seed_iterations in range(1, max_iter + 1):
            y0 = max(0, int(np.floor(sy)) - window_radius)
            y1 = min(height, int(np.ceil(sy)) + window_radius + 1)
            x0 = max(0, int(np.floor(sx)) - window_radius)
            x1 = min(width, int(np.ceil(sx)) + window_radius + 1)

            patch_s = coords[y0:y1, x0:x1].reshape(-1, 2)
            patch_r = appearance[y0:y1, x0:x1].reshape(-1, channels)
            delta_s = patch_s - (sy, sx)
            delta_r = patch_r - sr
            weights = np.exp(
                -np.sum(delta_s * delta_s, axis=1) * inv_2hs2
                -np.sum(delta_r * delta_r, axis=1) * inv_2hr2
            )
            weight_sum = float(weights.sum())
            if weight_sum < 1e-12:
                break

            next_s = np.sum(patch_s * weights[:, None], axis=0) / weight_sum
            next_r = np.sum(patch_r * weights[:, None], axis=0) / weight_sum
            step_s = np.linalg.norm(next_s - (sy, sx)) / h_s
            step_r = np.linalg.norm(next_r - sr) / h_r
            sy, sx, sr = float(next_s[0]), float(next_s[1]), next_r
            if max(step_s, step_r) < tol:
                break
        max_iterations_used = max(max_iterations_used, seed_iterations)
        current_s[seed_index] = (sy, sx)
        current_r[seed_index] = sr

    modes_s, modes_r = _merge_modes(current_s, current_r, radius_s, radius_r)

    labels = np.empty(height * width, dtype=np.int32)
    appearance_flat = appearance.reshape(-1, channels)
    mode_features = np.concatenate((modes_s / h_s, modes_r / h_r), axis=1)
    mode_tree = cKDTree(mode_features)
    for start in range(0, height * width, 8192):
        stop = min(start + 8192, height * width)
        pixels = np.concatenate(
            (coords_flat[start:stop] / h_s, appearance_flat[start:stop] / h_r),
            axis=1,
        )
        labels[start:stop] = mode_tree.query(pixels, k=1, workers=1)[1]
    labels = labels.reshape(height, width)
    used_modes = np.unique(labels)
    remap = np.empty(len(modes_s), dtype=np.int32)
    remap[used_modes] = np.arange(len(used_modes), dtype=np.int32)
    labels = remap[labels]
    modes_s = modes_s[used_modes]
    modes_r = modes_r[used_modes]
    mode_order = np.asarray(
        sorted(
            range(len(modes_s)),
            key=lambda index: (*modes_r[index], *modes_s[index]),
        ),
        dtype=np.intp,
    )
    ordered_remap = np.empty(len(mode_order), dtype=np.int32)
    ordered_remap[mode_order] = np.arange(len(mode_order), dtype=np.int32)
    labels = ordered_remap[labels]
    modes_s = modes_s[mode_order]
    modes_r = modes_r[mode_order]

    result: Dict[str, Any] = {
        "labels": labels,
        "reconstructed": modes_r[labels],
        "modes_s": modes_s,
        "modes_r": modes_r,
        "mode_count": int(len(modes_s)),
        "seed_count": int(len(seeds_s)),
        "effective_seed_stride": int(stride),
        "seed_stride": int(seed_stride),
        "h_s": float(h_s),
        "h_r": float(h_r),
        "tol": float(tol),
        "merge_radius_s": float(radius_s),
        "merge_radius_r": float(radius_r),
        "max_iter": int(max_iter),
        "max_seed_iterations": int(max_iterations_used),
    }
    return result
