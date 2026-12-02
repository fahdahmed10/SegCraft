"""Thresholding algorithms, dispatcher, and API router."""
from .adaptive import adaptive_threshold_global, adaptive_threshold_local
from .common import to_gray_uint8
from .dispatcher import threshold_image
from .optimal import optimal_threshold, optimal_threshold_local
from .otsu import otsu_threshold, otsu_threshold_local
from .spectral import spectral_threshold, spectral_threshold_local
from .router import router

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
