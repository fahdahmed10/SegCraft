"""Region growing over H x W x C feature maps."""
from __future__ import annotations

import heapq
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (
    appearance_channels,
    gaussian_smooth,
    label_boundaries,
    paint_with_means,
    relabel_consecutive,
    validate_finite_features,
)

_NEIGH8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_NEIGH4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]
_COMPARE_MODES = ("region_mean", "seed", "neighbor")


def _grow(
    app: np.ndarray,
    labels: np.ndarray,
    sums: Dict[int, np.ndarray],
    counts: Dict[int, int],
    seeds: Sequence[Tuple[int, Tuple[int, int]]],
    threshold: float,
    offsets: Sequence[Tuple[int, int]],
    compare: str,
) -> None:
    """Grow all given seeds simultaneously with one queue."""
    height, width, _ = app.shape
    seed_value: Dict[int, np.ndarray] = {}
    queue = deque()
    for lab, (y, x) in seeds:
        if labels[y, x] != -1:
            continue
        labels[y, x] = lab
        sums[lab] = app[y, x].copy()
        counts[lab] = 1
        seed_value[lab] = app[y, x].copy()
        queue.append((y, x, lab))

    while queue:
        y, x, lab = queue.popleft()
        for dy, dx in offsets:
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= height or nx < 0 or nx >= width or labels[ny, nx] != -1:
                continue
            if compare == "region_mean":
                reference = sums[lab] / counts[lab]
            elif compare == "seed":
                reference = seed_value[lab]
            elif compare == "neighbor":
                reference = app[y, x]
            else:
                raise ValueError("compare must be region_mean, seed or neighbor")
            if np.linalg.norm(app[ny, nx] - reference) <= threshold:
                labels[ny, nx] = lab
                sums[lab] += app[ny, nx]
                counts[lab] += 1
                queue.append((ny, nx, lab))


def _merge_small_regions(
    app: np.ndarray, labels: np.ndarray, min_size: int
) -> np.ndarray:
    """Give every region smaller than min_size to its most similar touching region."""
    _, _, channels = app.shape
    region_count = int(labels.max()) + 1
    if region_count <= 1:
        return labels
    flat_app = app.reshape(-1, channels)
    flat_labels = labels.ravel()
    sizes = np.bincount(flat_labels, minlength=region_count).astype(np.float64)
    sums = np.stack(
        [
            np.bincount(flat_labels, weights=flat_app[:, channel], minlength=region_count)
            for channel in range(channels)
        ],
        axis=1,
    )

    neighbours: List[set[int]] = [set() for _ in range(region_count)]
    for first, second in (
        (labels[:, :-1], labels[:, 1:]),
        (labels[:-1, :], labels[1:, :]),
    ):
        different = first != second
        for left, right in set(zip(first[different].tolist(), second[different].tolist())):
            neighbours[left].add(right)
            neighbours[right].add(left)

    parent = list(range(region_count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    heap = [(sizes[i], i) for i in range(region_count) if sizes[i] < min_size]
    heapq.heapify(heap)
    while heap:
        size, index = heapq.heappop(heap)
        if find(index) != index or sizes[index] != size or size >= min_size:
            continue
        touching = {find(other) for other in neighbours[index]} - {index}
        if not touching:
            continue
        mean = sums[index] / sizes[index]
        best = min(
            touching,
            key=lambda other: np.linalg.norm(sums[other] / sizes[other] - mean),
        )
        parent[index] = best
        sums[best] += sums[index]
        sizes[best] += sizes[index]
        neighbours[best] |= neighbours[index]
        neighbours[best].discard(best)
        if sizes[best] < min_size:
            heapq.heappush(heap, (sizes[best], best))

    roots = np.array([find(i) for i in range(region_count)])
    return relabel_consecutive(roots[labels]).astype(np.int32)


def region_growing_segment(
    feats: np.ndarray,
    is_grayscale: bool,
    threshold: float = 0.08,
    seeds: Optional[Sequence[Tuple[int, int]]] = None,
    connectivity: int = 8,
    compare: str = "region_mean",
    min_region_size: int = 100,
    smooth_sigma: float = 1.0,
) -> Dict[str, Any]:
    """Region growing on a feature map.

    ``seeds=None`` (or an empty sequence) runs automatic mode: every still
    unlabeled pixel becomes a seed, one region at a time, until the whole image
    is labeled.  Explicit ``(row, col)`` seeds run interactive mode: only those
    regions grow and unreached pixels stay label ``-1``.
    """
    values = np.asarray(feats, dtype=np.float64)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"Expected a non-empty (H, W, C) feature map, got {values.shape}.")
    validate_finite_features(values)
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if compare not in _COMPARE_MODES:
        raise ValueError("compare must be region_mean, seed or neighbor.")
    if min_region_size < 0:
        raise ValueError("min_region_size must be non-negative.")
    if smooth_sigma < 0:
        raise ValueError("smooth_sigma must be non-negative.")

    app = appearance_channels(values, is_grayscale)
    height, width, _ = app.shape
    work = gaussian_smooth(app, smooth_sigma)
    offsets = _NEIGH8 if connectivity == 8 else _NEIGH4

    labels = np.full((height, width), -1, dtype=np.int32)
    sums: Dict[int, np.ndarray] = {}
    counts: Dict[int, int] = {}

    interactive = seeds is not None and len(seeds) > 0
    if interactive:
        clean = [
            (int(np.clip(y, 0, height - 1)), int(np.clip(x, 0, width - 1)))
            for y, x in seeds
        ]
        _grow(
            work,
            labels,
            sums,
            counts,
            list(enumerate(clean)),
            float(threshold),
            offsets,
            compare,
        )
        used_seeds = clean
    else:
        lab = 0
        used_seeds: List[Tuple[int, int]] = []
        for y in range(height):
            for x in range(width):
                if labels[y, x] == -1:
                    _grow(
                        work,
                        labels,
                        sums,
                        counts,
                        [(lab, (y, x))],
                        float(threshold),
                        offsets,
                        compare,
                    )
                    used_seeds.append((y, x))
                    lab += 1
        labels = _merge_small_regions(work, labels, int(min_region_size))

    labels = relabel_consecutive(labels)
    return {
        "labels": labels,
        "reconstructed": paint_with_means(app, labels),
        "boundaries": label_boundaries(labels),
        "seeds": used_seeds,
        "seed_mode": "interactive" if interactive else "automatic",
        "n_seeds": len(used_seeds) if interactive else 0,
        "n_regions": int(labels.max()) + 1,
        "threshold": float(threshold),
        "connectivity": int(connectivity),
        "compare": compare,
        "smooth_sigma": float(smooth_sigma),
        "min_region_size": int(min_region_size),
    }
