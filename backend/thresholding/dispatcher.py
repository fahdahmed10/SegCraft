"""Dispatcher for the thresholding algorithms."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Tuple

import numpy as np

from .adaptive import adaptive_threshold_global, adaptive_threshold_local
from .optimal import optimal_threshold, optimal_threshold_local
from .otsu import otsu_threshold, otsu_threshold_local
from .spectral import spectral_threshold, spectral_threshold_local


def threshold_image(img: np.ndarray, method: str, mode: str = "global", **params: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Dispatch to the core function for (method, mode).

    method: "optimal" | "otsu" | "spectral" | "adaptive";  mode: "global" | "local".
    Keyword parameters not accepted by the selected function are ignored.
    Example: threshold_image(img, "otsu", "local", window=64, overlap=0.5, min_std=8)
    """
    table: Dict[str, Tuple[Callable, Callable]] = {
        "optimal": (optimal_threshold, optimal_threshold_local),
        "otsu": (otsu_threshold, otsu_threshold_local),
        "spectral": (spectral_threshold, spectral_threshold_local),
        "adaptive": (adaptive_threshold_global, adaptive_threshold_local),
    }
    if method not in table:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(table)}")
    if mode not in ("global", "local"):
        raise ValueError(f"unknown mode {mode!r}; choose 'global' or 'local'")
    fn = table[method][1 if mode == "local" else 0]
    accepted = inspect.signature(fn).parameters
    return fn(img, **{k: v for k, v in params.items() if k in accepted})
