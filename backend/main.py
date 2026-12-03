"""FastAPI application entry point for SegCraft."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .thresholding.router import router as thresholding_router
from .segmentation.router import router as segmentation_router

app = FastAPI(
    title="SegCraft API",
    description="Classical image thresholding and clustering segmentation backend.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(thresholding_router)
app.include_router(segmentation_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Basic readiness probe."""
    return {"status": "ok"}
