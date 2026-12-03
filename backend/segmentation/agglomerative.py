"""SLIC superpixels followed by agglomerative merging."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    appearance_channels,
    label_boundaries,
    paint_with_means,
    relabel_consecutive,
    validate_finite_features,
)

_LINKAGES = ("single", "complete", "average", "ward")


def _slic_superpixels(
    app: np.ndarray,
    n_superpixels: int = 300,
    compactness: float = 10.0,
    n_iter: int = 10,
) -> np.ndarray:
    """SLIC on an (H, W, C) appearance map whose values are roughly 0..100."""
    height, width, channels = app.shape
    step = max(2, int(np.sqrt(height * width / n_superpixels)))
    ys = np.arange(step // 2, height, step)
    xs = np.arange(step // 2, width, step)
    if ys.size == 0:
        ys = np.array([height // 2])
    if xs.size == 0:
        xs = np.array([width // 2])
    centers_y = np.repeat(ys, len(xs)).astype(np.float64)
    centers_x = np.tile(xs, len(ys)).astype(np.float64)
    center_count = len(centers_y)
    center_colors = app[centers_y.astype(int), centers_x.astype(int)].copy()

    yy, xx = np.mgrid[0:height, 0:width]
    yy = yy.astype(np.float64)
    xx = xx.astype(np.float64)
    compactness_sq = (compactness / step) ** 2

    for _ in range(n_iter):
        distance = np.full((height, width), np.inf)
        labels = np.full((height, width), -1, dtype=np.int32)
        for index in range(center_count):
            y0, y1 = max(0, int(centers_y[index]) - step), min(
                height, int(centers_y[index]) + step + 1
            )
            x0, x1 = max(0, int(centers_x[index]) - step), min(
                width, int(centers_x[index]) + step + 1
            )
            color_distance = np.sum(
                (app[y0:y1, x0:x1] - center_colors[index]) ** 2, axis=2
            )
            spatial_distance = (
                (yy[y0:y1, x0:x1] - centers_y[index]) ** 2
                + (xx[y0:y1, x0:x1] - centers_x[index]) ** 2
            )
            total = color_distance + compactness_sq * spatial_distance
            window_distance = distance[y0:y1, x0:x1]
            better = total < window_distance
            window_distance[better] = total[better]
            labels[y0:y1, x0:x1][better] = index

        lost = labels < 0
        if lost.any():
            lost_y, lost_x = yy[lost], xx[lost]
            color_distance = np.sum(
                (app[lost][:, None, :] - center_colors[None, :, :]) ** 2, axis=2
            )
            spatial_distance = (
                (lost_y[:, None] - centers_y[None, :]) ** 2
                + (lost_x[:, None] - centers_x[None, :]) ** 2
            )
            labels[lost] = np.argmin(
                color_distance + compactness_sq * spatial_distance, axis=1
            ).astype(np.int32)

        flat = labels.ravel()
        counts = np.bincount(flat, minlength=center_count).astype(np.float64)
        present = counts > 0
        new_y = np.bincount(flat, weights=yy.ravel(), minlength=center_count)
        new_x = np.bincount(flat, weights=xx.ravel(), minlength=center_count)
        centers_y[present] = new_y[present] / counts[present]
        centers_x[present] = new_x[present] / counts[present]
        for channel in range(channels):
            sums = np.bincount(
                flat, weights=app[..., channel].ravel(), minlength=center_count
            )
            center_colors[present, channel] = sums[present] / counts[present]

    return relabel_consecutive(labels)


def _adjacency(superpixel_labels: np.ndarray, count: int) -> np.ndarray:
    adjacency = np.zeros((count, count), dtype=bool)
    for first, second in (
        (superpixel_labels[:, :-1], superpixel_labels[:, 1:]),
        (superpixel_labels[:-1, :], superpixel_labels[1:, :]),
    ):
        different = first != second
        adjacency[first[different], second[different]] = True
        adjacency[second[different], first[different]] = True
    return adjacency


def agglomerative_merge(
    features: np.ndarray,
    sizes: np.ndarray,
    linkage: str = "average",
    n_clusters: int = 8,
    distance_threshold: Optional[float] = None,
    adjacency: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int, float, int]]]:
    """Bottom-up merging of ``n`` items.

    ``linkage`` is single, complete, average or ward.  ``adjacency`` is an
    optional ``(n, n)`` boolean matrix restricting which clusters may merge.
    Returns ``(cluster id per item, [(id_a, id_b, cost, new_id), ...])``.
    """
    values = np.array(features, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("features must be a non-empty (n, C) array.")
    count = values.shape[0]
    sizes_array = np.array(sizes, dtype=np.float64, copy=True)
    if sizes_array.shape != (count,):
        raise ValueError("sizes must contain one entry per feature row.")
    if np.any(sizes_array <= 0):
        raise ValueError("sizes must all be positive.")
    if linkage not in _LINKAGES:
        raise ValueError("linkage must be single, complete, average or ward.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if distance_threshold is not None and distance_threshold < 0:
        raise ValueError("distance_threshold must be non-negative.")
    if adjacency is not None:
        adjacency = np.asarray(adjacency, dtype=bool)
        if adjacency.shape != (count, count):
            raise ValueError("adjacency must be an (n, n) matrix.")

    active = np.ones(count, dtype=bool)
    ids = np.arange(count)
    allowed = (
        np.ones((count, count), dtype=bool) if adjacency is None else adjacency.copy()
    )
    np.fill_diagonal(allowed, False)

    difference = values[:, None, :] - values[None, :, :]
    if linkage == "ward":
        distances = (
            sizes_array[:, None]
            * sizes_array[None, :]
            / (sizes_array[:, None] + sizes_array[None, :])
        ) * np.sum(difference**2, axis=2)
    else:
        distances = np.sqrt(np.sum(difference**2, axis=2))

    members = {index: [index] for index in range(count)}
    history: List[Tuple[int, int, float, int]] = []
    next_id = count
    active_count = count

    while active_count > n_clusters:
        cost = np.where(
            allowed & active[:, None] & active[None, :], distances, np.inf
        )
        flat = int(np.argmin(cost))
        first, second = divmod(flat, count)
        best = cost[first, second]
        if not np.isfinite(best):
            break
        if distance_threshold is not None and best > distance_threshold:
            break

        if linkage == "single":
            new_row = np.minimum(distances[first], distances[second])
        elif linkage == "complete":
            new_row = np.maximum(distances[first], distances[second])
        elif linkage == "average":
            new_row = (
                sizes_array[first] * distances[first]
                + sizes_array[second] * distances[second]
            ) / (sizes_array[first] + sizes_array[second])
        else:  # ward
            mean = (
                sizes_array[first] * values[first]
                + sizes_array[second] * values[second]
            ) / (sizes_array[first] + sizes_array[second])
            values[first] = mean
            new_size = sizes_array[first] + sizes_array[second]
            squared = np.sum((values - mean) ** 2, axis=1)
            new_row = (sizes_array * new_size / (sizes_array + new_size)) * squared

        history.append((int(ids[first]), int(ids[second]), float(best), next_id))
        sizes_array[first] += sizes_array[second]
        distances[first, :] = new_row
        distances[:, first] = new_row
        distances[first, first] = np.inf
        allowed[first, :] |= allowed[second, :]
        allowed[:, first] |= allowed[:, second]
        allowed[first, first] = False
        active[second] = False
        members[next_id] = members.pop(int(ids[first])) + members.pop(
            int(ids[second])
        )
        ids[first] = next_id
        next_id += 1
        active_count -= 1

    cluster_of = np.zeros(count, dtype=np.int32)
    for cluster, (_, points) in enumerate(members.items()):
        cluster_of[points] = cluster
    return cluster_of, history


def agglomerative_segment(
    feats: np.ndarray,
    is_grayscale: bool,
    n_superpixels: int = 300,
    compactness: float = 10.0,
    n_clusters: int = 6,
    linkage: str = "ward",
    distance_threshold: Optional[float] = None,
    adjacent_only: bool = True,
    pos_weight: float = 0.0,
    appearance_scale: Optional[float] = None,
    n_iter: int = 10,
) -> Dict[str, Any]:
    """Superpixels (SLIC) followed by hierarchical merging of the superpixels."""
    values = np.asarray(feats, dtype=np.float64)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"Expected a non-empty (H, W, C) feature map, got {values.shape}.")
    validate_finite_features(values)
    if n_superpixels < 1:
        raise ValueError("n_superpixels must be at least 1.")
    if compactness <= 0:
        raise ValueError("compactness must be positive.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if linkage not in _LINKAGES:
        raise ValueError("linkage must be single, complete, average or ward.")
    if distance_threshold is not None and distance_threshold < 0:
        raise ValueError("distance_threshold must be non-negative.")
    if pos_weight < 0:
        raise ValueError("pos_weight must be non-negative.")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")

    app = appearance_channels(values, is_grayscale)
    height, width, channels = app.shape
    if appearance_scale is None:
        appearance_scale = 100.0 if float(app.max()) <= 1.5 else 1.0
    if appearance_scale <= 0:
        raise ValueError("appearance_scale must be positive.")
    scaled = app * float(appearance_scale)

    superpixels = _slic_superpixels(
        scaled, int(n_superpixels), float(compactness), int(n_iter)
    )
    count = int(superpixels.max()) + 1
    flat = superpixels.ravel()
    sizes = np.bincount(flat, minlength=count).astype(np.float64)
    means = np.stack(
        [
            np.bincount(
                flat, weights=scaled[..., channel].ravel(), minlength=count
            )
            / sizes
            for channel in range(channels)
        ],
        axis=1,
    )
    merge_features = means
    if pos_weight > 0:
        yy, xx = np.mgrid[0:height, 0:width]
        centers_y = (
            np.bincount(
                flat,
                weights=yy.ravel().astype(np.float64),
                minlength=count,
            )
            / sizes
            / max(height, width)
        )
        centers_x = (
            np.bincount(
                flat,
                weights=xx.ravel().astype(np.float64),
                minlength=count,
            )
            / sizes
            / max(height, width)
        )
        merge_features = np.hstack(
            [
                means,
                pos_weight
                * 100.0
                * np.stack([centers_y, centers_x], axis=1),
            ]
        )

    adjacency = _adjacency(superpixels, count) if adjacent_only else None
    cluster_of, history = agglomerative_merge(
        merge_features,
        sizes,
        linkage=linkage,
        n_clusters=n_clusters,
        distance_threshold=distance_threshold,
        adjacency=adjacency,
    )
    labels = cluster_of[superpixels].astype(np.int32)
    return {
        "labels": labels,
        "reconstructed": paint_with_means(app, labels),
        "boundaries": label_boundaries(labels),
        "superpixels": superpixels,
        "superpixel_boundaries": label_boundaries(superpixels),
        "n_superpixels": count,
        "n_superpixels_requested": int(n_superpixels),
        "n_regions": int(labels.max()) + 1,
        "merge_history": history,
        "compactness": float(compactness),
        "n_clusters_requested": int(n_clusters),
        "linkage": linkage,
        "distance_threshold": distance_threshold,
        "adjacent_only": bool(adjacent_only),
        "appearance_scale": float(appearance_scale),
        "n_iter": int(n_iter),
    }
