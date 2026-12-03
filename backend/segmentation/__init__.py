"""Unsupervised image segmentation algorithms and API routes."""
from .agglomerative import agglomerative_merge, agglomerative_segment
from .common import (
    appearance_channels,
    extract_features,
    gaussian_smooth,
    is_effectively_grayscale,
    label_boundaries,
    paint_with_means,
    relabel_consecutive,
)
from .kmeans import kmeans_segment
from .mean_shift import mean_shift
from .region_growing import region_growing_segment
from .router import router

__all__ = [
    "agglomerative_merge",
    "agglomerative_segment",
    "appearance_channels",
    "extract_features",
    "gaussian_smooth",
    "is_effectively_grayscale",
    "kmeans_segment",
    "label_boundaries",
    "mean_shift",
    "paint_with_means",
    "region_growing_segment",
    "relabel_consecutive",
    "router",
]
