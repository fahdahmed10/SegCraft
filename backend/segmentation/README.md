# Segmentation Module (Reserved for Basel & Fahd)

This package is reserved for the unsupervised clustering / region segmentation pipeline (K-means, region growing, agglomerative clustering, mean shift).

## Integration Guide

1. Implement your core algorithms and FastAPI `APIRouter` inside `backend/segmentation/` (for example, `router.py` with `prefix="/api/segmentation"`).
2. Mount the router in `backend/main.py`:

```python
from .segmentation.router import router as segmentation_router

app.include_router(segmentation_router)
```

3. Keep `backend/thresholding/` self-contained and unmodified.
