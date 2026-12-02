"""Feature extraction and dispatch for segmentation methods."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .common import extract_features, is_effectively_grayscale, reconstructed_image
from .kmeans import kmeans_segment
from .mean_shift import mean_shift


def segment_image(
    image: np.ndarray,
    algorithm: str,
    feature_mode: str,
    gray_feature_type: str,
    rgb_feature_type: str,
    lambda_pos: float,
    normalize_intensity: bool,
    **params: Any,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return (labels, display reconstruction, algorithm metadata)."""
    if feature_mode not in ("auto", "grayscale", "color"):
        raise ValueError("feature_mode must be 'auto', 'grayscale', or 'color'.")
    grayscale = feature_mode == "grayscale" or (
        feature_mode == "auto" and is_effectively_grayscale(image)
    )
    features = extract_features(
        image,
        feature_mode=feature_mode,
        gray_feature_type=gray_feature_type,
        rgb_feature_type=rgb_feature_type,
        lambda_pos=lambda_pos,
        normalize_intensity=normalize_intensity,
    )

    if algorithm == "kmeans":
        result = kmeans_segment(features, **params)
        cluster_count = int(np.unique(result["labels"]).size)
        metadata = {
            "cluster_count": cluster_count,
            "n_iter": result["n_iter"],
            "n_clusters_requested": result["n_clusters"],
            "similarity_metric": result["similarity_metric"],
            "max_iter": result["max_iter"],
            "tol": result["tol"],
            "random_state": result["random_state"],
            "centroids": result["centroids"].tolist(),
        }
    elif algorithm == "mean_shift":
        result = mean_shift(
            features,
            is_grayscale=grayscale,
            gray_feature_type=gray_feature_type,
            **params,
        )
        cluster_count = int(result["mode_count"])
        metadata = {
            "mode_count": cluster_count,
            "seed_count": result["seed_count"],
            "effective_seed_stride": result["effective_seed_stride"],
            "max_iter": result["max_iter"],
            "seed_stride": result["seed_stride"],
            "h_s": result["h_s"],
            "h_r": result["h_r"],
            "tol": result["tol"],
            "merge_radius_s": result["merge_radius_s"],
            "merge_radius_r": result["merge_radius_r"],
            "max_seed_iterations": result["max_seed_iterations"],
            "modes_spatial": result["modes_s"].tolist(),
            "modes_appearance": result["modes_r"].tolist(),
        }
    else:
        raise ValueError("Unknown algorithm; choose 'kmeans' or 'mean_shift'.")

    output = reconstructed_image(
        result["reconstructed"],
        grayscale=grayscale,
        rgb_feature_type=rgb_feature_type,
        normalize_intensity=normalize_intensity,
    )
    metadata.update(
        {
            "algorithm": algorithm,
            "feature_mode": feature_mode,
            "grayscale": grayscale,
            "gray_feature_type": gray_feature_type,
            "rgb_feature_type": rgb_feature_type,
            "lambda_pos": float(lambda_pos),
            "normalize_intensity": bool(normalize_intensity),
        }
    )
    return result["labels"], output, metadata
