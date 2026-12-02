"""Backward-compatible exports for the thresholding algorithms."""
from .adaptive import adaptive_threshold_global, adaptive_threshold_local
from .common import (
    _edge_to_threshold,
    _fold_hists,
    _gaussian_kernel_1d,
    _hist256,
    _hist_std,
    _interp_axis,
    _interp_to_image,
    _local_meta,
    _render_classes,
    _tile_histograms,
    _tile_layout,
    _tile_setup,
    to_gray_uint8,
)
from .dispatcher import threshold_image
from .optimal import _intermeans_batch, optimal_threshold, optimal_threshold_local
from .otsu import _otsu_batch, otsu_threshold, otsu_threshold_local
from .spectral import _multiotsu_bounds, spectral_threshold, spectral_threshold_local
