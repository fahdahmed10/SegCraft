"""Image encoding/decoding, synthetic sample generation, colormap rendering, and histogram helpers."""
from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
from PIL import Image, ImageOps

from .thresholding_core import to_gray_uint8

SUPPORTED_COLORMAPS = ("gray", "viridis", "nipy_spectral", "turbo", "magma", "Reds")


def make_test_image(h: int = 480, w: int = 640, seed: int = 7) -> np.ndarray:
    """Synthetic image: uneven illumination + objects at several gray levels + thin bars + noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 40 + 90 * (xx / w)                                           # illumination ramp (stresses global methods)
    for cx, cy, rad, add in [(120, 130, 70, 70), (330, 110, 55, 45), (520, 160, 80, 70),
                             (200, 340, 85, 45), (450, 350, 60, 75), (580, 420, 40, 40)]:
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < rad ** 2] += add         # discs at different contrast
    for k in range(8):                                                 # thin bars (stress local methods)
        x0 = 40 + k * 70
        img[420:450, x0:x0 + 14] += 60
    img += rng.normal(0, 5, (h, w)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an HxW uint8 grayscale array."""
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        gray = im.convert("L")
        return to_gray_uint8(np.asarray(gray))


def encode_png_base64(arr: np.ndarray) -> str:
    """Encode a 2-D grayscale or 3-D RGB/RGBA uint8 array as a base64 PNG string."""
    a = np.asarray(arr)
    if a.dtype == np.bool_:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if a.ndim not in (2, 3):
        raise ValueError(f"Expected 2-D or 3-D image array, got shape {a.shape}")
    im = Image.fromarray(a)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def apply_colormap(
    arr: np.ndarray,
    cmap: str = "gray",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Apply a supported matplotlib colormap to a 2-D scalar/label array, returning uint8 grayscale or RGB."""
    if cmap not in SUPPORTED_COLORMAPS:
        raise ValueError(f"Unsupported colormap {cmap!r}; choose from {SUPPORTED_COLORMAPS}")

    raw = np.asarray(arr)
    if cmap == "gray" and vmin == 0 and vmax == 255 and raw.dtype == np.uint8 and raw.ndim == 2:
        return raw

    data = np.asarray(raw, dtype=np.float64)
    lo = float(np.nanmin(data)) if vmin is None else float(vmin)
    hi = float(np.nanmax(data)) if vmax is None else float(vmax)
    if hi > lo:
        norm = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(data, dtype=np.float64)

    if cmap == "gray":
        return np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)

    rgba = matplotlib.colormaps[cmap](norm)
    return np.clip(np.rint(rgba[..., :3] * 255.0), 0, 255).astype(np.uint8)


def render_colormap_base64(
    arr: np.ndarray,
    cmap: str = "gray",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> str:
    """Render a 2-D array through `apply_colormap` and encode it as a base64 PNG string."""
    return encode_png_base64(apply_colormap(arr, cmap=cmap, vmin=vmin, vmax=vmax))


def compute_histogram(img: np.ndarray) -> List[int]:
    """Return 256-bin intensity counts for a grayscale uint8 image."""
    gray = to_gray_uint8(img)
    return np.bincount(gray.ravel(), minlength=256).astype(int).tolist()


def compute_cdf(img: np.ndarray) -> List[float]:
    """Return the 256-point normalized cumulative histogram (CDF) in [0.0, 1.0]."""
    gray = to_gray_uint8(img)
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    return (np.cumsum(counts) / max(gray.size, 1)).tolist()


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy types to native Python primitives and map NaN/Inf floats to None."""
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return value


def sanitize_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-safe copy of core metadata with the raw NumPy `diagnostics` dict stripped."""
    cleaned = {k: v for k, v in meta.items() if k != "diagnostics"}
    return to_json_safe(cleaned)
