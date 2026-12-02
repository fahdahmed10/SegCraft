"""FastAPI routes for cached-image clustering segmentation."""
from __future__ import annotations

import time
from typing import Any, Dict, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..thresholding.image_utils import (
    encode_png_base64,
    render_colormap_base64,
    to_json_safe,
)
from ..thresholding.router import get_cached_source_image
from .dispatcher import segment_image

router = APIRouter(prefix="/api/segmentation", tags=["segmentation"])
_MAX_MEAN_SHIFT_PIXELS = 2_000_000


class SegmentationRunRequest(BaseModel):
    image_id: str
    algorithm: Literal["kmeans", "mean_shift"]
    feature_mode: Literal["auto", "grayscale", "color"] = "auto"
    gray_feature_type: Literal["only_intensity", "intensity_position"] = "intensity_position"
    rgb_feature_type: Literal["RGB", "LAB"] = "RGB"
    lambda_pos: float = Field(default=0.05, ge=0.0, le=10.0)
    normalize_intensity: bool = True
    n_clusters: int = Field(default=3, ge=1, le=64)
    similarity_metric: Literal["Euclidean", "Mahalanobis", "Cosine", "Manhattan"] = "Euclidean"
    max_iter: Optional[int] = Field(default=None, ge=1, le=500)
    tol: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    random_state: Optional[int] = Field(default=42, ge=0, le=2_147_483_647)
    h_s: float = Field(default=8.0, gt=0.0, le=128.0)
    h_r: float = Field(default=0.2, gt=0.0, le=1000.0)
    seed_stride: int = Field(default=20, ge=1, le=1024)
    merge_radius_s: Optional[float] = Field(default=None, ge=0.0, le=512.0)
    merge_radius_r: Optional[float] = Field(default=None, ge=0.0, le=1000.0)


class SegmentationRunResponse(BaseModel):
    image_id: str
    algorithm: str
    width: int
    height: int
    label_map_base64: str
    reconstructed_base64: str
    cluster_count: int
    ms: float
    meta: Dict[str, Any]


@router.post("/run", response_model=SegmentationRunResponse)
def run_segmentation(req: SegmentationRunRequest) -> Dict[str, Any]:
    """Run K-Means or Mean Shift on an uploaded or cached sample image."""
    image = get_cached_source_image(req.image_id)
    if (
        req.algorithm == "mean_shift"
        and image.shape[0] * image.shape[1] > _MAX_MEAN_SHIFT_PIXELS
    ):
        raise HTTPException(
            status_code=413,
            detail=(
                "Mean Shift is limited to 2,000,000 pixels per request. "
                "Resize the image or increase seed_stride for a coarser seed grid."
            ),
        )

    max_iter = req.max_iter if req.max_iter is not None else (
        100 if req.algorithm == "kmeans" else 10
    )
    tol = req.tol if req.tol is not None else (
        1e-4 if req.algorithm == "kmeans" else 1e-3
    )
    algorithm_params: Dict[str, Any]
    if req.algorithm == "kmeans":
        algorithm_params = {
            "n_clusters": req.n_clusters,
            "similarity_metric": req.similarity_metric,
            "max_iter": max_iter,
            "tol": tol,
            "random_state": req.random_state,
        }
    else:
        algorithm_params = {
            "h_s": req.h_s,
            "h_r": req.h_r,
            "max_iter": max_iter,
            "tol": tol,
            "seed_stride": req.seed_stride,
            "merge_radius_s": req.merge_radius_s,
            "merge_radius_r": req.merge_radius_r,
        }

    started = time.perf_counter()
    try:
        labels, reconstructed, metadata = segment_image(
            image,
            req.algorithm,
            req.feature_mode,
            req.gray_feature_type,
            req.rgb_feature_type,
            req.lambda_pos,
            req.normalize_intensity,
            **algorithm_params,
        )
    except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    cluster_count = int(np.unique(labels).size)

    return {
        "image_id": req.image_id,
        "algorithm": req.algorithm,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "label_map_base64": render_colormap_base64(
            labels,
            cmap="turbo",
            vmin=0.0,
            vmax=float(max(int(np.max(labels)), 1)),
            boundary_overlay=True,
        ),
        "reconstructed_base64": encode_png_base64(reconstructed),
        "cluster_count": cluster_count,
        "ms": float(elapsed_ms),
        "meta": to_json_safe(metadata),
    }
