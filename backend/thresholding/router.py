"""FastAPI routes wrapping thresholding algorithms and comparison."""
from __future__ import annotations

import inspect
import threading
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .comparison import run_comparison, time_call
from .image_utils import (
    compute_cdf,
    compute_histogram,
    decode_image_bytes,
    encode_png_base64,
    render_colormap_base64,
    sanitize_meta,
    to_json_safe,
)
from .adaptive import adaptive_threshold_global, adaptive_threshold_local
from .dispatcher import threshold_image
from .samples import make_sample

router = APIRouter(prefix="/api/thresholding", tags=["thresholding"])

_MAX_CACHED_IMAGES = 64
_IMAGE_CACHE: OrderedDict[str, Tuple[np.ndarray, str, np.ndarray]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _store_image(
    img: np.ndarray, filename: str, source_img: Optional[np.ndarray] = None
) -> str:
    """Cache the grayscale thresholding image and its original-color segmentation source."""
    image_id = str(uuid.uuid4())
    with _CACHE_LOCK:
        _IMAGE_CACHE[image_id] = (img, filename, img if source_img is None else source_img)
        _IMAGE_CACHE.move_to_end(image_id)
        while len(_IMAGE_CACHE) > _MAX_CACHED_IMAGES:
            _IMAGE_CACHE.popitem(last=False)
    return image_id


def _get_image(image_id: str) -> Tuple[np.ndarray, str]:
    """Retrieve a cached image by UUID or raise HTTP 404."""
    with _CACHE_LOCK:
        entry = _IMAGE_CACHE.get(image_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Image {image_id!r} not found in cache. Upload an image or fetch /api/thresholding/sample first.",
            )
        _IMAGE_CACHE.move_to_end(image_id)
        return entry[0], entry[1]


def get_cached_source_image(image_id: str) -> np.ndarray:
    """Retrieve original oriented pixels for segmentation or raise HTTP 404."""
    with _CACHE_LOCK:
        entry = _IMAGE_CACHE.get(image_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Image {image_id!r} not found in cache. Upload an image or fetch /api/thresholding/sample first.",
            )
        _IMAGE_CACHE.move_to_end(image_id)
        return entry[2]


def _image_payload(
    image_id: str,
    filename: str,
    img: np.ndarray,
    source_img: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    h, w = img.shape
    payload: Dict[str, Any] = {
        "image_id": image_id,
        "filename": filename,
        "width": int(w),
        "height": int(h),
        "image_base64": encode_png_base64(img),
        "histogram": compute_histogram(img),
    }
    if source_img is not None:
        payload["source_base64"] = encode_png_base64(source_img)
    return payload


class ImageResponse(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    image_base64: str
    histogram: List[int]
    source_base64: Optional[str] = None


class ThresholdRunRequest(BaseModel):
    image_id: str
    method: Literal["optimal", "otsu", "spectral", "adaptive"]
    mode: Literal["global", "local", "both"] = "both"
    init_mode: Literal["mean", "median", "midpoint", "manual"] = "mean"
    init_value: float = Field(default=128.0, ge=0.0, le=255.0)
    tol: float = Field(default=0.5, gt=0.0, le=100.0)
    max_iter: int = Field(default=50, ge=1, le=1000)
    bins: int = Field(default=256, ge=2, le=256)
    local_bins: int = Field(default=64, ge=2, le=256)
    n_classes: int = Field(default=3, ge=2, le=8)
    output: Literal["levels", "means"] = "levels"
    cmap: Literal["gray", "viridis", "nipy_spectral", "turbo"] = "gray"
    adaptive_method: Literal["mean", "gaussian"] = "mean"
    window: Optional[int] = Field(default=None, ge=3, le=512)
    overlap: float = Field(default=0.5, ge=0.0, le=0.9)
    min_std: float = Field(default=8.0, ge=0.0, le=128.0)
    C: Optional[float] = Field(default=None, ge=-255.0, le=255.0)
    sigma: float = Field(default=0.0, ge=0.0, le=256.0)
    pad_mode: Literal["edge", "reflect"] = "edge"


class SeparabilityPoint(BaseModel):
    k: int
    separability: Optional[float]


class RowProfile(BaseModel):
    row: int
    intensity: List[int]
    threshold_curves: List[List[Optional[float]]]


class GlobalRunResult(BaseModel):
    output_base64: str
    ms: Optional[float]
    meta: Dict[str, Any]
    diagnostics: Dict[str, Any]


class LocalRunResult(BaseModel):
    output_base64: str
    ms: Optional[float]
    meta: Dict[str, Any]
    threshold_min: Optional[float]
    threshold_max: Optional[float]
    heatmap_base64: Optional[str]
    row_profile: Optional[RowProfile] = None


class ThresholdRunResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    image_id: str
    method: str
    mode: str
    global_result: Optional[GlobalRunResult] = Field(
        default=None, alias="global", serialization_alias="global"
    )
    local: Optional[LocalRunResult] = None


class CompareRequest(BaseModel):
    image_id: str
    n_classes: int = Field(default=3, ge=2, le=4)
    window: int = Field(default=64, ge=8, le=512)
    overlap: float = Field(default=0.5, ge=0.0, le=0.9)
    min_std: float = Field(default=8.0, ge=0.0, le=128.0)
    local_bins: int = Field(default=64, ge=2, le=256)
    adaptive_window: int = Field(default=31, ge=3, le=255)
    C: float = Field(default=5.0, ge=-255.0, le=255.0)
    method: Literal["mean", "gaussian"] = "mean"
    repeats: int = Field(default=3, ge=1, le=50)


class GlobalVsLocalItem(BaseModel):
    family: str
    global_base64: str
    local_base64: str
    diff_base64: str
    global_thresholds: str
    local_thresholds: str
    global_ms: Optional[float]
    local_ms: Optional[float]
    ratio: Optional[float]
    diff_percent: Optional[float]


class CustomVsLibraryRow(BaseModel):
    family: str
    mode: str
    tag: str
    name: str
    custom_base64: str
    library_base64: str
    disagreement_base64: str
    thr_c: str
    thr_l: str
    ms_c: Optional[float]
    ms_l: Optional[float]
    ratio: Optional[float]
    agree: Optional[float]
    miou: Optional[float]
    lib: str
    note: str


class ComparisonCharts(BaseModel):
    tags: List[str]
    custom_ms: List[Optional[float]]
    library_ms: List[Optional[float]]
    agree: List[Optional[float]]
    miou: List[Optional[float]]


class GlobalVsLocalTableRow(BaseModel):
    method: str
    global_ms: Optional[float]
    local_ms: Optional[float]
    ratio: Optional[float]
    diff_percent: Optional[float]


class LibraryComparisonTableRow(BaseModel):
    method: str
    mode: str
    lib: str
    thr_c: str
    thr_l: str
    ms_c: Optional[float]
    ms_l: Optional[float]
    ratio: Optional[float]
    agree: Optional[float]
    miou: Optional[float]
    note: str


class SummaryTables(BaseModel):
    global_vs_local_table: List[GlobalVsLocalTableRow]
    library_comparison_table: List[LibraryComparisonTableRow]


class CompareResponse(BaseModel):
    image_id: str
    global_vs_local: List[GlobalVsLocalItem]
    custom_vs_library: List[CustomVsLibraryRow]
    charts: ComparisonCharts
    summary_tables: SummaryTables


def _invoke_threshold(
    img: np.ndarray,
    req: ThresholdRunRequest,
    submode: Literal["global", "local"],
) -> Tuple[Tuple[np.ndarray, Dict[str, Any]], float]:
    """Execute the requested method/submode via threshold_image wrapped in time_call."""
    effective_window = req.window if req.window is not None else (31 if req.method == "adaptive" else 64)
    effective_c = req.C if req.C is not None else (5.0 if req.method == "adaptive" else 0.0)
    effective_bins = req.local_bins if (req.method == "spectral" and submode == "local") else req.bins

    params: Dict[str, Any] = {
        "init_mode": req.init_mode,
        "init_value": float(req.init_value),
        "tol": float(req.tol),
        "max_iter": int(req.max_iter),
        "bins": int(effective_bins),
        "n_classes": int(req.n_classes),
        "output": req.output,
        "window": int(effective_window),
        "overlap": float(req.overlap),
        "min_std": float(req.min_std),
        "C": float(effective_c),
        "sigma": float(req.sigma),
        "pad_mode": req.pad_mode,
    }

    # Note: threshold_image defines `method` as a normal parameter, so Python cannot pass
    # `method="gaussian"` inside `**params`. When adaptive_method is non-default ("gaussian"),
    # dispatch directly to the corresponding adaptive core function.
    if req.method == "adaptive" and req.adaptive_method != "mean":
        fn = adaptive_threshold_local if submode == "local" else adaptive_threshold_global
        accepted = inspect.signature(fn).parameters
        filtered = {k: v for k, v in params.items() if k in accepted}
        filtered["method"] = req.adaptive_method
        return time_call(fn, img, repeats=1, **filtered)

    return time_call(threshold_image, img, req.method, submode, repeats=1, **params)


def _build_global_diagnostics(
    img: np.ndarray,
    req: ThresholdRunRequest,
    raw_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Build method-specific JSON diagnostics for global mode."""
    if req.method == "optimal":
        return {"history": to_json_safe(raw_meta["history"])}
    if req.method == "otsu":
        diag = raw_meta["diagnostics"]
        return {
            "candidate_thresholds": to_json_safe(diag["candidate_thresholds"]),
            "sigma_b": to_json_safe(diag["sigma_b"]),
            "separability": to_json_safe(raw_meta["separability"]),
        }
    if req.method == "spectral":
        curve = [
            {
                "k": k,
                "separability": to_json_safe(
                    threshold_image(img, "spectral", "global", n_classes=k, bins=req.bins)[1]["separability"]
                ),
            }
            for k in range(2, 9)
        ]
        return {
            "thresholds": to_json_safe(raw_meta["thresholds"]),
            "separability_curve": curve,
            "class_means": to_json_safe(raw_meta["class_means"]),
        }
    return {
        "cdf": compute_cdf(img),
        "percent_above": to_json_safe(100.0 * float(np.mean(img > raw_meta["threshold"]))),
    }


@router.post("/upload", response_model=ImageResponse)
async def upload_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Decode an uploaded image file to grayscale uint8, cache it by UUID, and return metadata."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        img, source_img = decode_image_bytes(data, include_color=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    filename = file.filename or "uploaded_image.png"
    image_id = _store_image(img, filename, source_img)
    return _image_payload(image_id, filename, img, source_img)


@router.get("/sample", response_model=ImageResponse)
def get_sample_image(
    kind: Literal["thresholding", "segmentation"] = "thresholding",
) -> Dict[str, Any]:
    """Generate a curated synthetic sample, cache it, and return metadata."""
    img, source_img, filename = make_sample(kind)
    image_id = _store_image(img, filename, source_img)
    return _image_payload(image_id, filename, img, source_img)


@router.post("/run", response_model=ThresholdRunResponse)
def run_thresholding(req: ThresholdRunRequest) -> Dict[str, Any]:
    """Run global, local, or both thresholding modes on a cached image."""
    img, _ = _get_image(req.image_id)
    out_cmap = req.cmap if req.method == "spectral" else "gray"

    global_payload: Optional[Dict[str, Any]] = None
    local_payload: Optional[Dict[str, Any]] = None

    if req.mode in ("global", "both"):
        (out_g, meta_g), ms_g = _invoke_threshold(img, req, "global")
        global_payload = {
            "output_base64": render_colormap_base64(out_g, cmap=out_cmap, vmin=0, vmax=255),
            "ms": to_json_safe(ms_g),
            "meta": sanitize_meta(meta_g),
            "diagnostics": _build_global_diagnostics(img, req, meta_g),
        }

    if req.mode in ("local", "both"):
        (out_l, meta_l), ms_l = _invoke_threshold(img, req, "local")
        diag_l = meta_l.get("diagnostics", {})
        tmap = diag_l.get("threshold_map")
        heatmap_b64 = render_colormap_base64(tmap, cmap="magma") if tmap is not None else None

        row_profile: Optional[Dict[str, Any]] = None
        if req.method == "spectral":
            mid_row = img.shape[0] // 2
            tmaps = diag_l.get("threshold_maps", [])
            row_profile = {
                "row": int(mid_row),
                "intensity": img[mid_row].astype(int).tolist(),
                "threshold_curves": [to_json_safe(tm[mid_row]) for tm in tmaps],
            }

        local_payload = {
            "output_base64": render_colormap_base64(out_l, cmap=out_cmap, vmin=0, vmax=255),
            "ms": to_json_safe(ms_l),
            "meta": sanitize_meta(meta_l),
            "threshold_min": to_json_safe(meta_l.get("threshold_min")),
            "threshold_max": to_json_safe(meta_l.get("threshold_max")),
            "heatmap_base64": heatmap_b64,
            "row_profile": row_profile,
        }

    return {
        "image_id": req.image_id,
        "method": req.method,
        "mode": req.mode,
        "global": global_payload,
        "local": local_payload,
    }


@router.post("/compare", response_model=CompareResponse)
def compare_methods(req: CompareRequest) -> Dict[str, Any]:
    """Run the full Cell 6A/6B benchmark comparing custom Global vs Local and custom vs OpenCV/skimage."""
    img, _ = _get_image(req.image_id)
    rows = run_comparison(
        img,
        int(req.n_classes),
        int(req.window),
        float(req.overlap),
        float(req.min_std),
        int(req.adaptive_window),
        float(req.C),
        req.method,
        int(req.local_bins),
        int(req.repeats),
    )

    families = list(dict.fromkeys(r["family"] for r in rows))

    def first(fam: str, mode_name: str) -> Dict[str, Any]:
        return next(r for r in rows if r["family"] == fam and r["mode"] == mode_name)

    global_vs_local: List[Dict[str, Any]] = []
    global_vs_local_table: List[Dict[str, Any]] = []
    for fam in families:
        g = first(fam, "Global")
        l = first(fam, "Local")
        diff_mask = g["c_lab"] != l["c_lab"]
        diff_pct = float(np.mean(diff_mask) * 100.0)
        ratio = (l["ms_c"] / g["ms_c"]) if g["ms_c"] else None
        global_vs_local.append(
            {
                "family": fam,
                "global_base64": encode_png_base64(g["c_img"]),
                "local_base64": encode_png_base64(l["c_img"]),
                "diff_base64": render_colormap_base64(diff_mask, cmap="Reds", vmin=0.0, vmax=1.0),
                "global_thresholds": g["thr_c"],
                "local_thresholds": l["thr_c"],
                "global_ms": to_json_safe(g["ms_c"]),
                "local_ms": to_json_safe(l["ms_c"]),
                "ratio": to_json_safe(ratio),
                "diff_percent": to_json_safe(diff_pct),
            }
        )
        global_vs_local_table.append(
            {
                "method": fam,
                "global_ms": to_json_safe(g["ms_c"]),
                "local_ms": to_json_safe(l["ms_c"]),
                "ratio": to_json_safe(ratio),
                "diff_percent": to_json_safe(diff_pct),
            }
        )

    custom_vs_library: List[Dict[str, Any]] = []
    library_comparison_table: List[Dict[str, Any]] = []
    for r in rows:
        disagree_mask = r["c_lab"] != r["l_lab"]
        ratio = (r["ms_c"] / r["ms_l"]) if r["ms_l"] else None
        custom_vs_library.append(
            {
                "family": r["family"],
                "mode": r["mode"],
                "tag": r["tag"],
                "name": r["name"],
                "custom_base64": encode_png_base64(r["c_img"]),
                "library_base64": encode_png_base64(r["l_img"]),
                "disagreement_base64": render_colormap_base64(disagree_mask, cmap="Reds", vmin=0.0, vmax=1.0),
                "thr_c": r["thr_c"],
                "thr_l": r["thr_l"],
                "ms_c": to_json_safe(r["ms_c"]),
                "ms_l": to_json_safe(r["ms_l"]),
                "ratio": to_json_safe(ratio),
                "agree": to_json_safe(r["agree"]),
                "miou": to_json_safe(r["miou"]),
                "lib": r["lib"],
                "note": r["note"],
            }
        )
        library_comparison_table.append(
            {
                "method": r["family"],
                "mode": r["mode"],
                "lib": r["lib"],
                "thr_c": r["thr_c"],
                "thr_l": r["thr_l"],
                "ms_c": to_json_safe(r["ms_c"]),
                "ms_l": to_json_safe(r["ms_l"]),
                "ratio": to_json_safe(ratio),
                "agree": to_json_safe(r["agree"]),
                "miou": to_json_safe(r["miou"]),
                "note": r["note"],
            }
        )

    charts = {
        "tags": [r["tag"] for r in rows],
        "custom_ms": [to_json_safe(r["ms_c"]) for r in rows],
        "library_ms": [to_json_safe(r["ms_l"]) for r in rows],
        "agree": [to_json_safe(r["agree"]) for r in rows],
        "miou": [to_json_safe(r["miou"]) for r in rows],
    }

    return {
        "image_id": req.image_id,
        "global_vs_local": global_vs_local,
        "custom_vs_library": custom_vs_library,
        "charts": charts,
        "summary_tables": {
            "global_vs_local_table": global_vs_local_table,
            "library_comparison_table": library_comparison_table,
        },
    }
