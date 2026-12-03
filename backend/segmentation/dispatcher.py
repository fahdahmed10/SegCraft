"""Feature extraction and dispatch for segmentation methods."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from .agglomerative import agglomerative_segment
from .common import extract_features, is_effectively_grayscale, reconstructed_image
from .kmeans import kmeans_segment
from .mean_shift import mean_shift
from .region_growing import region_growing_segment

_MAX_ALGORITHM_SIDE = 384
_NEW_ALGORITHMS = ("region_growing", "agglomerative")


def _prepare_for_algorithm(
    image: np.ndarray,
) -> Tuple[np.ndarray, float, int, int]:
    """Drop alpha and shrink the longer side to at most 384 pixels."""
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] > 3:
        array = array[..., :3]
    height, width = array.shape[:2]
    if max(height, width) <= _MAX_ALGORITHM_SIDE:
        return array, 1.0, int(height), int(width)

    scale = _MAX_ALGORITHM_SIDE / float(max(height, width))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        array, (new_width, new_height), interpolation=cv2.INTER_AREA
    )
    return resized, float(scale), int(new_height), int(new_width)


def _restore_size(array: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize back to the original image dimensions."""
    if array.shape[:2] == target_shape:
        return array
    return cv2.resize(
        array,
        (int(target_shape[1]), int(target_shape[0])),
        interpolation=cv2.INTER_NEAREST,
    )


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
    algorithm = algorithm.strip().lower()
    grayscale = feature_mode == "grayscale" or (
        feature_mode == "auto" and is_effectively_grayscale(image)
    )

    processed = image
    resize_scale = 1.0
    processed_shape = (int(image.shape[0]), int(image.shape[1]))
    if algorithm in _NEW_ALGORITHMS:
        processed, resize_scale, processed_height, processed_width = _prepare_for_algorithm(
            image
        )
        processed_shape = (processed_height, processed_width)

    features = extract_features(
        processed,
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
    elif algorithm == "region_growing":
        algorithm_params = dict(params)
        requested_seeds = algorithm_params.get("seeds")
        if requested_seeds:
            algorithm_params["seeds"] = [
                (
                    int(round(int(row) * resize_scale)),
                    int(round(int(col) * resize_scale)),
                )
                for row, col in requested_seeds
            ]
        else:
            algorithm_params["seeds"] = None
        if algorithm_params.get("threshold") is None:
            algorithm_params["threshold"] = (
                10.0 if (not grayscale and rgb_feature_type == "LAB") else 0.08
            )
        result = region_growing_segment(
            features, is_grayscale=grayscale, **algorithm_params
        )
        cluster_count = int(result["n_regions"])
        metadata = {
            "n_regions": cluster_count,
            "threshold": result["threshold"],
            "connectivity": result["connectivity"],
            "compare": result["compare"],
            "smooth_sigma": result["smooth_sigma"],
            "min_region_size": result["min_region_size"],
            "seed_mode": result["seed_mode"],
            "n_seeds": result["n_seeds"],
            "seeds": result["seeds"] if result["seed_mode"] == "interactive" else [],
        }
    elif algorithm == "agglomerative":
        result = agglomerative_segment(
            features, is_grayscale=grayscale, **params
        )
        cluster_count = int(result["n_regions"])
        metadata = {
            "n_regions": cluster_count,
            "n_superpixels": result["n_superpixels"],
            "n_superpixels_requested": result["n_superpixels_requested"],
            "compactness": result["compactness"],
            "linkage": result["linkage"],
            "n_clusters_requested": result["n_clusters_requested"],
            "distance_threshold": result["distance_threshold"],
            "adjacent_only": result["adjacent_only"],
            "appearance_scale": result["appearance_scale"],
            "merge_count": len(result["merge_history"]),
        }
    else:
        raise ValueError(
            "Unknown algorithm; choose 'kmeans', 'mean_shift', "
            "'region_growing' or 'agglomerative'."
        )

    output = reconstructed_image(
        result["reconstructed"],
        grayscale=grayscale,
        rgb_feature_type=rgb_feature_type,
        normalize_intensity=normalize_intensity,
    )
    labels = result["labels"]
    if algorithm in _NEW_ALGORITHMS:
        labels = _restore_size(labels, (int(image.shape[0]), int(image.shape[1])))
        output = _restore_size(output, (int(image.shape[0]), int(image.shape[1])))

    metadata.update(
        {
            "algorithm": algorithm,
            "feature_mode": feature_mode,
            "grayscale": grayscale,
            "gray_feature_type": gray_feature_type,
            "rgb_feature_type": rgb_feature_type,
            "lambda_pos": float(lambda_pos),
            "normalize_intensity": bool(normalize_intensity),
            "resize_scale": float(resize_scale),
            "processed_width": int(processed_shape[1]),
            "processed_height": int(processed_shape[0]),
        }
    )
    return labels, output, metadata
