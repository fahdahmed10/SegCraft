"""K-Means clustering with notebook-compatible distance metrics."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .common import validate_finite_features

_METRICS = ("euclidean", "mahalanobis", "cosine", "manhattan")
_MAX_PAIR_VALUES = 1_000_000


def _simple_random_init(
    features: np.ndarray, n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
    indices = rng.choice(features.shape[0], size=n_clusters, replace=False)
    return features[indices].astype(np.float64, copy=True)


def _compute_mahalanobis_inv_cov(features: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    if features.shape[0] <= 1:
        return np.eye(features.shape[1], dtype=np.float64)
    cov = np.atleast_2d(np.cov(features, rowvar=False, bias=False))
    return np.linalg.pinv(cov + reg * np.eye(cov.shape[0], dtype=np.float64))


def _normalize_rows(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norms, eps)


def _compute_distances(
    features: np.ndarray,
    centroids: np.ndarray,
    metric: str,
    inv_cov: Optional[np.ndarray] = None,
) -> np.ndarray:
    if metric == "euclidean":
        delta = features[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.linalg.norm(delta, axis=-1)
    if metric == "manhattan":
        delta = features[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.sum(np.abs(delta), axis=-1)
    if metric == "cosine":
        similarities = _normalize_rows(features) @ _normalize_rows(centroids).T
        return np.clip(1.0 - similarities, 0.0, 2.0)
    if metric == "mahalanobis":
        if inv_cov is None:
            raise ValueError("Mahalanobis distance requires an inverse covariance matrix.")
        delta = features[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        transformed = np.einsum("nkc,cd->nkd", delta, inv_cov, optimize=True)
        squared = np.sum(transformed * delta, axis=-1)
        return np.sqrt(np.maximum(squared, 0.0))
    raise ValueError(f"Unsupported similarity metric {metric!r}.")


def _assign_labels(
    features: np.ndarray,
    centroids: np.ndarray,
    metric: str,
    inv_cov: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.empty(features.shape[0], dtype=np.int32)
    nearest = np.empty(features.shape[0], dtype=np.float64)
    chunk_size = max(
        1, _MAX_PAIR_VALUES // max(centroids.shape[0] * features.shape[1], 1)
    )
    for start in range(0, features.shape[0], chunk_size):
        stop = min(start + chunk_size, features.shape[0])
        distances = _compute_distances(features[start:stop], centroids, metric, inv_cov)
        labels[start:stop] = np.argmin(distances, axis=1)
        nearest[start:stop] = np.min(distances, axis=1)
    return labels, nearest


def kmeans_segment(
    features: np.ndarray,
    n_clusters: int = 4,
    similarity_metric: str = "Euclidean",
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: Optional[int] = 42,
    return_centroid_image: bool = True,
) -> Dict[str, Any]:
    """Cluster an HxWxD feature map and return integer labels and cluster centers."""
    if not isinstance(features, np.ndarray) or features.size == 0:
        raise ValueError("Input features must be a non-empty NumPy array.")
    if features.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2-D (N, D) or 3-D (H, W, D) features, got {features.shape}."
        )
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if max_iter < 1 or tol < 0:
        raise ValueError("max_iter must be positive and tol must be non-negative.")
    if random_state is not None and random_state < 0:
        raise ValueError("random_state must be non-negative or null.")

    spatial_shape = features.shape[:-1]
    feature_count = features.shape[-1]
    matrix = features.reshape(-1, feature_count).astype(np.float64)
    validate_finite_features(matrix)
    if n_clusters > matrix.shape[0]:
        raise ValueError(
            f"n_clusters ({n_clusters}) cannot exceed number of samples ({matrix.shape[0]})."
        )

    metric = similarity_metric.strip().lower()
    if metric not in _METRICS:
        raise ValueError(
            f"Unsupported similarity metric {similarity_metric!r}; choose Euclidean, "
            "Mahalanobis, Cosine, or Manhattan."
        )
    inv_cov = _compute_mahalanobis_inv_cov(matrix) if metric == "mahalanobis" else None
    working = _normalize_rows(matrix) if metric == "cosine" else matrix
    rng = np.random.default_rng(random_state)
    centroids = _simple_random_init(working, n_clusters, rng)

    labels = np.zeros(working.shape[0], dtype=np.int32)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        new_labels, nearest = _assign_labels(working, centroids, metric, inv_cov)
        new_centroids = np.empty_like(centroids)
        for cluster in range(n_clusters):
            members = working[new_labels == cluster]
            if members.size:
                if metric == "manhattan":
                    new_centroids[cluster] = np.median(members, axis=0)
                elif metric == "cosine":
                    new_centroids[cluster] = _normalize_rows(
                        np.mean(members, axis=0, keepdims=True)
                    )[0]
                else:
                    new_centroids[cluster] = np.mean(members, axis=0)
                continue

            # Use a distinct far-away sample for each empty cluster.
            farthest = int(np.argmax(nearest))
            new_centroids[cluster] = working[farthest]
            new_labels[farthest] = cluster
            nearest[farthest] = -np.inf

        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids, labels = new_centroids, new_labels
        if shift <= tol:
            break

    result: Dict[str, Any] = {
        "labels": labels.reshape(spatial_shape),
        "centroids": centroids,
        "n_iter": iterations,
        "n_clusters": n_clusters,
        "similarity_metric": similarity_metric,
        "max_iter": max_iter,
        "tol": float(tol),
        "random_state": random_state,
    }
    if return_centroid_image:
        result["reconstructed"] = centroids[labels].reshape(
            *spatial_shape, feature_count
        )
    return result
