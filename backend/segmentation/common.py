"""Feature extraction and display conversion shared by segmentation algorithms."""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from ..thresholding.common import _gaussian_kernel_1d, to_gray_uint8


def is_effectively_grayscale(image: np.ndarray, tol: int = 1) -> bool:
    """Return whether an image is grayscale or has equal RGB channels within ``tol``."""
    array = np.asarray(image)
    if array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 1):
        return True
    if array.ndim != 3 or array.shape[2] < 3:
        return False
    rgb = array[..., :3].astype(np.int16, copy=False)
    return bool(
        np.max(np.abs(rgb[..., 0] - rgb[..., 1])) <= tol
        and np.max(np.abs(rgb[..., 1] - rgb[..., 2])) <= tol
    )


def extract_features(
    image: np.ndarray,
    feature_mode: str = "auto",
    gray_feature_type: str = "intensity_position",
    rgb_feature_type: str = "RGB",
    lambda_pos: float = 0.5,
    normalize_intensity: bool = True,
) -> np.ndarray:
    """Convert an HxW grayscale or HxWx3 RGB image into notebook-compatible features."""
    array = np.asarray(image)
    if array.size == 0 or array.ndim not in (2, 3):
        raise ValueError(f"Expected a non-empty grayscale or RGB image, got {array.shape}.")
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported image shape: {array.shape}.")

    if feature_mode not in ("auto", "grayscale", "color"):
        raise ValueError("feature_mode must be 'auto', 'grayscale', or 'color'.")
    grayscale = feature_mode == "grayscale" or (
        feature_mode == "auto" and is_effectively_grayscale(array)
    )
    if grayscale:
        gray = to_gray_uint8(array).astype(np.float32)
        if normalize_intensity:
            gray /= 255.0
        if gray_feature_type == "only_intensity":
            return gray[..., np.newaxis]
        if gray_feature_type == "intensity_position":
            height, width = gray.shape
            y_idx, x_idx = np.indices((height, width), dtype=np.float32)
            y_pos = y_idx / max(height - 1, 1) * lambda_pos
            x_pos = x_idx / max(width - 1, 1) * lambda_pos
            return np.stack((gray, y_pos, x_pos), axis=-1)
        raise ValueError(
            f"Unknown grayscale feature type {gray_feature_type!r}; "
            "choose 'only_intensity' or 'intensity_position'."
        )

    if array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 1):
        rgb = np.repeat(array.reshape(*array.shape[:2], 1), 3, axis=-1)
    else:
        rgb = array[..., :3]
    if rgb.dtype != np.uint8:
        raise TypeError("Color feature extraction requires an 8-bit RGB image.")
    if rgb_feature_type == "RGB":
        features = rgb.astype(np.float32)
        if normalize_intensity:
            features /= 255.0
        return features
    if rgb_feature_type == "LAB":
        if normalize_intensity:
            return cv2.cvtColor(
                rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB
            )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    raise ValueError(
        f"Unknown color feature type {rgb_feature_type!r}; choose 'RGB' or 'LAB'."
    )


def reconstructed_image(
    reconstructed: np.ndarray,
    grayscale: bool,
    rgb_feature_type: str,
    normalize_intensity: bool,
) -> np.ndarray:
    """Convert reconstructed feature vectors into a displayable uint8 image."""
    values = np.asarray(reconstructed, dtype=np.float32)
    if grayscale:
        intensity = values[..., 0]
        if normalize_intensity:
            intensity = intensity * 255.0
        return np.clip(np.rint(intensity), 0, 255).astype(np.uint8)
    if rgb_feature_type == "RGB":
        if normalize_intensity:
            values = values * 255.0
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)
    if rgb_feature_type == "LAB":
        if normalize_intensity:
            rgb = cv2.cvtColor(values, cv2.COLOR_LAB2RGB)
            return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        lab_uint8 = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2RGB)
    raise ValueError(f"Unknown color feature type {rgb_feature_type!r}.")


def validate_finite_features(features: np.ndarray) -> None:
    """Reject feature maps that would make clustering distances undefined."""
    if not np.all(np.isfinite(features)):
        raise ValueError("Feature values must all be finite.")


def appearance_channels(features: np.ndarray, is_grayscale: bool) -> np.ndarray:
    """Select the intensity or RGB/LAB channels that describe how a pixel looks."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"Expected a non-empty (H, W, C) feature map, got {values.shape}.")
    channels = 1 if is_grayscale else 3
    if values.shape[2] < channels:
        raise ValueError(
            f"Expected at least {channels} feature channels, got {values.shape[2]}."
        )
    return values[..., :channels]


def gaussian_smooth(features: np.ndarray, sigma: float) -> np.ndarray:
    """Separable edge-padded Gaussian blur reusing the thresholding kernel helper."""
    values = np.asarray(features, dtype=np.float64)
    if sigma <= 0:
        return values
    radius = max(1, int(np.ceil(3.0 * float(sigma))))
    kernel, _ = _gaussian_kernel_1d(2 * radius + 1, float(sigma))
    smoothed = values
    for axis in (0, 1):
        pad = [(0, 0)] * smoothed.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(smoothed, pad, mode="edge")
        accumulated = np.zeros_like(smoothed)
        length = smoothed.shape[axis]
        for offset, weight in enumerate(kernel):
            window = [slice(None)] * smoothed.ndim
            window[axis] = slice(offset, offset + length)
            accumulated += float(weight) * padded[tuple(window)]
        smoothed = accumulated
    return smoothed


def relabel_consecutive(labels: np.ndarray) -> np.ndarray:
    """Map used labels to 0..R-1 while preserving -1 (unreached) pixels."""
    values = np.asarray(labels)
    result = np.full(values.shape, -1, dtype=np.int32)
    valid = values >= 0
    if np.any(valid):
        _, inverse = np.unique(values[valid], return_inverse=True)
        result[valid] = inverse.astype(np.int32)
    return result


def label_boundaries(labels: np.ndarray) -> np.ndarray:
    """Mark pixels whose right or bottom neighbour has a different label."""
    values = np.asarray(labels)
    boundaries = np.zeros(values.shape, dtype=bool)
    if values.shape[0] > 1:
        vertical = values[:-1, :] != values[1:, :]
        boundaries[:-1, :] |= vertical
        boundaries[1:, :] |= vertical
    if values.shape[1] > 1:
        horizontal = values[:, :-1] != values[:, 1:]
        boundaries[:, :-1] |= horizontal
        boundaries[:, 1:] |= horizontal
    return boundaries


def paint_with_means(app: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Paint every labelled pixel with the mean appearance value of its region."""
    values = np.asarray(app, dtype=np.float64)
    labels = np.asarray(labels)
    if values.ndim != 3 or labels.shape != values.shape[:2]:
        raise ValueError("Expected an (H, W, C) appearance map and matching labels.")
    height, width, channels = values.shape
    flat_labels = labels.ravel()
    flat_values = values.reshape(-1, channels)
    painted = np.zeros((height * width, channels), dtype=np.float64)
    valid = flat_labels >= 0
    if np.any(valid):
        valid_labels = flat_labels[valid]
        count = int(valid_labels.max()) + 1
        sizes = np.bincount(valid_labels, minlength=count).astype(np.float64)
        means = np.empty((count, channels), dtype=np.float64)
        for channel in range(channels):
            sums = np.bincount(
                valid_labels,
                weights=flat_values[valid, channel],
                minlength=count,
            )
            means[:, channel] = sums / np.maximum(sizes, 1.0)
        painted[valid] = means[valid_labels]
    return painted.reshape(height, width, channels)


__all__: Tuple[str, ...] = (
    "appearance_channels",
    "extract_features",
    "gaussian_smooth",
    "is_effectively_grayscale",
    "label_boundaries",
    "paint_with_means",
    "reconstructed_image",
    "relabel_consecutive",
    "validate_finite_features",
)
