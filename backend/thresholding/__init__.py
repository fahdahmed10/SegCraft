"""Thresholding module wrapping the verbatim NumPy core and benchmark comparison engine."""
from .router import router
from .thresholding_core import (
    adaptive_threshold_global,
    adaptive_threshold_local,
    optimal_threshold,
    optimal_threshold_local,
    otsu_threshold,
    otsu_threshold_local,
    spectral_threshold,
    spectral_threshold_local,
    threshold_image,
    to_gray_uint8,
)

__all__ = [
    "router",
    "to_gray_uint8",
    "optimal_threshold",
    "optimal_threshold_local",
    "otsu_threshold",
    "otsu_threshold_local",
    "spectral_threshold",
    "spectral_threshold_local",
    "adaptive_threshold_global",
    "adaptive_threshold_local",
    "threshold_image",
]
