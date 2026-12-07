# SegCraft — Complete Code Walkthrough

This document explains the SegCraft codebase section by section: the FastAPI backend, the React frontend, every thresholding and segmentation algorithm, every API parameter, the routers/endpoints, and how the notebook prototypes map to the production code.

It is written to be read alongside the source. File paths are relative to the repository root:

```text
SegCraft/
├── backend/
│   ├── main.py
│   ├── thresholding/
│   └── segmentation/
├── frontend/
│   └── src/
├── API_CONTRACT.md
└── README.md
```

The three original notebooks live one level above the repository, in `../notebooks/`:

- `Kmeans_MeanShift.ipynb`
- `Project4_RegionGrowing_Agglomerative.ipynb`
- `thresholding_segmentation_global_local (1).ipynb`

The backend is a production port of those notebooks. It does not import the notebooks at runtime.

---

## Table of contents

1. [System architecture](#1-system-architecture)
2. [Request lifecycle](#2-request-lifecycle)
3. [Routers and endpoints](#3-routers-and-endpoints)
4. [Shared image utilities](#4-shared-image-utilities)
5. [Thresholding common machinery](#5-thresholding-common-machinery)
6. [Optimal iterative intermeans](#6-optimal-iterative-intermeans)
7. [Otsu thresholding](#7-otsu-thresholding)
8. [Spectral / multi-level Otsu](#8-spectral--multi-level-otsu)
9. [Adaptive mean/Gaussian thresholding](#9-adaptive-mean-gaussian-thresholding)
10. [Master comparison engine](#10-master-comparison-engine)
11. [Segmentation feature extraction](#11-segmentation-feature-extraction)
12. [K-Means](#12-k-means)
13. [Mean Shift](#13-mean-shift)
14. [Region Growing](#14-region-growing)
15. [SLIC + Agglomerative](#15-slic--agglomerative)
16. [Segmentation dispatcher](#16-segmentation-dispatcher)
17. [Frontend architecture](#17-frontend-architecture)
18. [Notebook-to-backend helper mapping](#18-notebook-to-backend-helper-mapping)
19. [From-scratch / OpenCV audit](#19-from-scratch--opencv-audit)
20. [Complete parameter reference](#20-complete-parameter-reference)
21. [Complexity notes](#21-complexity-notes)
22. [Tests](#22-tests)
23. [Known caveats and design notes](#23-known-caveats-and-design-notes)
24. [Appendix: file map and run commands](#24-appendix-file-map-and-run-commands)

---

## 1. System architecture

SegCraft has three layers.

```text
┌──────────────────────────────────────────────────────────────┐
│ React frontend                                               │
│                                                              │
│  App.tsx                                                     │
│    ├── ThresholdingLab   → thresholding parameters/results   │
│    ├── MasterComparison  → global/local + library benchmark  │
│    └── SegmentationLab   → K-Means / Mean Shift / Region /   │
│                            Agglomerative                     │
│                                                              │
│  services/api.ts  → typed fetch wrapper                      │
│  types/api.ts     → request/response TypeScript contracts     │
└───────────────────────────────┬──────────────────────────────┘
                                │ HTTP + JSON / multipart
                                │ images as base64 PNG strings
┌───────────────────────────────▼──────────────────────────────┐
│ FastAPI backend                                              │
│                                                              │
│  main.py                                                     │
│    ├── /health                                               │
│    ├── thresholding router  (/api/thresholding/*)            │
│    └── segmentation router  (/api/segmentation/*)            │
│                                                              │
│  thresholding/                                               │
│    common.py, optimal.py, otsu.py, spectral.py,              │
│    adaptive.py, dispatcher.py, image_utils.py,               │
│    comparison.py, router.py                                  │
│                                                              │
│  segmentation/                                               │
│    common.py, kmeans.py, mean_shift.py,                      │
│    region_growing.py, agglomerative.py, dispatcher.py,       │
│    router.py                                                 │
│                                                              │
│  In-memory LRU image cache (64 images)                       │
└──────────────────────────────────────────────────────────────┘
```

### Backend responsibilities

- Decode uploaded images.
- Convert them to the representations each algorithm needs.
- Cache images by a UUID so the frontend does not re-upload on every parameter change.
- Run the requested algorithm.
- Encode result images as base64 PNG strings.
- Return timing, metadata, diagnostics, and comparison tables.
- Validate request parameters through Pydantic models.

### Frontend responsibilities

- Upload images or fetch one of the curated synthetic samples.
- Hold parameter state.
- Debounce and issue requests.
- Cancel stale requests with `AbortController`.
- Render original, global, local, label, reconstruction, and split-compare views.
- Keep an in-memory session history of thresholding and comparison runs.
- Provide light/dark themes, upload modal, history drawer, and splash screen.

### Why base64 images?

The API is JSON-first. Instead of serving image files from separate URLs, every result image is encoded as a raw base64 PNG string. The frontend converts it to a browser-displayable URL:

```ts
`data:image/png;base64,${base64}`
```

This keeps the API stateless and simple, at the cost of larger JSON payloads.

---

## 2. Request lifecycle

### 2.1 Startup and connection check

`App.tsx` runs a health check on mount:

```ts
await api.health(controller.signal)
```

If the backend is reachable, the frontend marks itself connected and, if no image is loaded yet, requests the default thresholding sample:

```ts
const sample = await api.sample('thresholding', controller.signal)
```

If the backend is unreachable, `BackendStatusBanner` is shown.

### 2.2 Image upload or sample

Upload:

```text
Frontend                          Backend
POST /api/thresholding/upload
multipart/form-data file   ─────►  decode_image_bytes()
                                  EXIF transpose
                                  grayscale L
                                  optional RGB source
                                  _store_image()
                                  LRU cache by UUID
                           ◄─────  image_id, width, height,
                                  grayscale base64, histogram,
                                  source RGB base64
```

Sample:

```text
GET /api/thresholding/sample?kind=thresholding|segmentation
                                  ───►  make_sample(kind)
                                        make_thresholding_sample()  # Nocturne, grayscale
                                        make_segmentation_sample()  # Koi Garden, RGB + gray
                                        _store_image()
                           ◄─────  same response shape
```

Nocturne is grayscale, so `source_base64` is omitted. Koi Garden returns a grayscale thresholding image plus an RGB source for segmentation.

### 2.3 Thresholding run

```text
Frontend                          Backend
POST /api/thresholding/run
JSON: image_id + params    ─────►  _get_image(image_id)
                                  threshold_image()
                                  render_colormap_base64()
                           ◄─────  global/local output images,
                                  timing, meta, diagnostics
```

`mode` may be `"global"`, `"local"`, or `"both"`. The response has separate `global` and `local` objects, and either can be `null`.

### 2.4 Comparison run

```text
POST /api/thresholding/compare
JSON: image_id + benchmark params
        │
        ▼
run_comparison()
  ├── custom global vs custom local
  ├── custom vs OpenCV
  └── custom vs scikit-image
        │
        ▼
base64 grids, disagreement masks,
charts, summary tables
```

### 2.5 Segmentation run

```text
POST /api/segmentation/run
JSON: image_id + algorithm + feature params + algorithm params
        │
        ▼
get_cached_source_image(image_id)
        │
        ▼
segment_image()
  ├── feature extraction
  ├── algorithm dispatch
  ├── optional downscale for Region Growing / Agglomerative
  └── optional restore to original size
        │
        ▼
label_map_base64 + reconstructed_base64 + meta + ms
```

### 2.6 Image cache

`backend/thresholding/router.py` keeps:

```python
_MAX_CACHED_IMAGES = 64
_IMAGE_CACHE: OrderedDict[str, Tuple[np.ndarray, str, np.ndarray]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
```

Each entry stores:

1. the grayscale image used by thresholding,
2. the original filename,
3. the source image used by segmentation (RGB for uploads and Koi Garden, grayscale for Nocturne).

`_store_image()` inserts a new UUID and evicts the least-recently-used entry when the cache exceeds 64. `_get_image()` and `get_cached_source_image()` move an entry to the end and raise HTTP 404 if it is missing.

This cache is per-process and in memory. Restarting the backend clears it. If the frontend receives a 404 during a threshold run, `App.tsx` attempts to re-upload the original file or reload the same sample kind, then retries once.

---

## 3. Routers and endpoints

### 3.1 What is a router?

A FastAPI `APIRouter` is a code-level collection of routes. It is not a hardware router and not a separate server. It groups related endpoints under a common prefix and OpenAPI tag.

```python
router = APIRouter(prefix="/api/thresholding", tags=["thresholding"])
```

`backend/main.py` creates the application and mounts the routers:

```python
app = FastAPI(title="SegCraft API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)
app.include_router(thresholding_router)
app.include_router(segmentation_router)
```

The result is:

- `/api/thresholding/*` handled by `backend/thresholding/router.py`
- `/api/segmentation/*` handled by `backend/segmentation/router.py`
- `/health` defined directly on the app

FastAPI automatically exposes interactive documentation at `/docs` and the OpenAPI schema at `/openapi.json`.

### 3.2 Endpoint table

| Method | Path | Request model | Response model | Purpose |
|---|---|---|---|---|
| `GET` | `/health` | none | `{"status": "ok"}` | Readiness probe |
| `POST` | `/api/thresholding/upload` | `multipart/form-data` with `file` | `ImageResponse` | Decode, cache, return grayscale + source |
| `GET` | `/api/thresholding/sample?kind=thresholding` or `?kind=segmentation` | none | `ImageResponse` | Generate and cache a curated sample |
| `POST` | `/api/thresholding/run` | `ThresholdRunRequest` | `ThresholdRunResponse` | Run global/local/both thresholding |
| `POST` | `/api/thresholding/compare` | `CompareRequest` | `CompareResponse` | Run global/local and library benchmark |
| `POST` | `/api/segmentation/run` | `SegmentationRunRequest` | `SegmentationRunResponse` | Run one segmentation algorithm |

### 3.3 `ImageResponse`

Defined in `backend/thresholding/router.py`:

```python
class ImageResponse(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    image_base64: str
    histogram: List[int]
    source_base64: Optional[str] = None
```

`image_base64` is always the grayscale PNG. `source_base64` is the oriented RGB PNG for uploads and Koi Garden, and is omitted for Nocturne.

### 3.4 `POST /api/thresholding/upload`

- Reads the uploaded bytes.
- Rejects empty files with HTTP 400.
- Calls `decode_image_bytes(data, include_color=True)`.
- Catches `UnidentifiedImageError`, `OSError`, and `ValueError` and returns HTTP 400.
- Caches the grayscale image and RGB source.
- Returns `_image_payload(...)`.

### 3.5 `GET /api/thresholding/sample`

- Accepts `kind=thresholding` (default) or `kind=segmentation`.
- Calls `make_sample(kind)` with defaults `h=480`, `w=640`.
- `thresholding` → **Nocturne**, a grayscale study saved as `sample_nocturne.png`.
- `segmentation` → **Koi Garden**, an RGB study saved as `sample_koi_garden.png`; its grayscale conversion is cached for thresholding and the RGB array is retained as the segmentation source.
- Caches the image and returns the same payload shape as upload.

### 3.6 `POST /api/thresholding/run`

The request model is `ThresholdRunRequest`:

```python
image_id: str
method: Literal["optimal", "otsu", "spectral", "adaptive"]
mode: Literal["global", "local", "both"] = "both"
init_mode: Literal["mean", "median", "midpoint", "manual"] = "mean"
init_value: float = 128.0
tol: float = 0.5
max_iter: int = 50
bins: int = 256
local_bins: int = 64
n_classes: int = 3
output: Literal["levels", "means"] = "levels"
cmap: Literal["gray", "viridis", "nipy_spectral", "turbo"] = "gray"
adaptive_method: Literal["mean", "gaussian"] = "mean"
window: Optional[int] = None
overlap: float = 0.5
min_std: float = 8.0
C: Optional[float] = None
sigma: float = 0.0
pad_mode: Literal["edge", "reflect"] = "edge"
```

Important details:

- `window=None` resolves to `31` for Adaptive and `64` for tiled methods.
- `C=None` resolves to `5.0` for Adaptive and `0.0` for tiled methods.
- For Spectral local mode, `local_bins` is used instead of `bins`.
- `_invoke_threshold()` builds a flat parameter dictionary.
- `threshold_image()` filters that dictionary with `inspect.signature`, so unused parameters are ignored safely.
- Adaptive Gaussian is handled specially: `threshold_image()` already has a parameter named `method`, so the router calls `adaptive_threshold_global/local` directly when `adaptive_method="gaussian"`.

The response model is `ThresholdRunResponse`:

```python
class ThresholdRunResponse(BaseModel):
    image_id: str
    method: str
    mode: str
    global_result: Optional[GlobalRunResult] = Field(
        default=None, alias="global", serialization_alias="global"
    )
    local: Optional[LocalRunResult] = None
```

`global` is a Python keyword, so the Python field is named `global_result` and aliased to `"global"` in JSON.

`GlobalRunResult` contains:

- `output_base64`
- `ms`
- `meta`
- `diagnostics`

`LocalRunResult` contains:

- `output_base64`
- `ms`
- `meta`
- `threshold_min`
- `threshold_max`
- `heatmap_base64`
- `row_profile` (only for Spectral local)

### 3.7 `POST /api/thresholding/compare`

The request model is `CompareRequest`:

```python
image_id: str
n_classes: int = 3          # 2..4
window: int = 64            # 8..512
overlap: float = 0.5        # 0..0.9
min_std: float = 8.0
local_bins: int = 64
adaptive_window: int = 31
C: float = 5.0
method: Literal["mean", "gaussian"] = "mean"
repeats: int = 3            # 1..50
```

`n_classes` is capped at 4 because `skimage.threshold_multiotsu` becomes expensive quickly.

The response contains:

- `global_vs_local`: custom global image, custom local image, difference mask, thresholds, timings, ratio, percent difference.
- `custom_vs_library`: custom image, library image, disagreement mask, thresholds, timings, ratio, agreement percentage, mean IoU, library name, note.
- `charts`: tags, custom/library timings, agreement, mean IoU.
- `summary_tables`: global-vs-local and library-comparison rows.

### 3.8 `POST /api/segmentation/run`

The request model is `SegmentationRunRequest`:

```python
image_id: str
algorithm: Literal["kmeans", "mean_shift", "region_growing", "agglomerative"]
feature_mode: Literal["auto", "grayscale", "color"] = "auto"
gray_feature_type: Literal["only_intensity", "intensity_position"] = "intensity_position"
rgb_feature_type: Literal["RGB", "LAB"] = "RGB"
lambda_pos: float = 0.05
normalize_intensity: bool = True
n_clusters: int = 3
similarity_metric: Literal["Euclidean", "Mahalanobis", "Cosine", "Manhattan"] = "Euclidean"
max_iter: Optional[int] = None
tol: Optional[float] = None
random_state: Optional[int] = 42
h_s: float = 8.0
h_r: float = 0.2
seed_stride: int = 20
merge_radius_s: Optional[float] = None
merge_radius_r: Optional[float] = None
threshold: Optional[float] = None
connectivity: Literal[4, 8] = 8
compare: Literal["region_mean", "seed", "neighbor"] = "region_mean"
smooth_sigma: float = 1.0
min_region_size: int = 100
seeds: Optional[List[Tuple[int, int]]] = None
n_superpixels: int = 300
compactness: float = 10.0
linkage: Literal["single", "complete", "average", "ward"] = "ward"
distance_threshold: Optional[float] = None
adjacent_only: bool = True
```

Defaults that depend on the algorithm:

- `max_iter`: 100 for K-Means, 10 for Mean Shift.
- `tol`: `1e-4` for K-Means, `1e-3` for Mean Shift.
- `threshold`: `0.08` for grayscale/RGB Region Growing, `10.0` for LAB Region Growing.
- `merge_radius_s`: `0.5 * h_s`.
- `merge_radius_r`: `0.5 * h_r`.

Mean Shift has an additional hard limit: images larger than 2,000,000 pixels return HTTP 413.

The response model is:

```python
class SegmentationRunResponse(BaseModel):
    image_id: str
    algorithm: str
    width: int
    height: int
    label_map_base64: str
    reconstructed_base64: str
    cluster_count: int
    n_regions: int
    ms: float
    meta: Dict[str, Any]
```

The label map is rendered with the `turbo` colormap and boundary overlay. The reconstructed image is the algorithm's own reconstruction:

- K-Means: centroid values.
- Mean Shift: mode appearance values.
- Region Growing: per-region mean appearance.
- Agglomerative: per-cluster mean appearance.

### 3.9 Error behavior

- `400`: empty or invalid upload.
- `404`: image UUID not in cache.
- `413`: Mean Shift image too large.
- `422`: invalid parameters, unsupported features, non-finite features, or Mean Shift work-budget exceeded.

FastAPI/Pydantic also returns `422` automatically for schema violations such as an out-of-range field.

---

## 4. Shared image utilities

`backend/thresholding/image_utils.py` and `backend/thresholding/common.py` contain the low-level helpers used across the backend.

### 4.1 `to_gray_uint8`

`common.py::to_gray_uint8(img)` converts any of these to an `H×W uint8` grayscale image:

- `H×W` grayscale
- `H×W×1`
- `H×W×3`
- `H×W×4`
- `uint8`, `bool`, or floating-point arrays

Color conversion uses ITU-R 601 luma:

```text
Y = 0.299 R + 0.587 G + 0.114 B
```

Rules:

- `bool` → `0` or `255`.
- Float values in `[0, 1]` are scaled to `[0, 255]`.
- Other floats are rounded and clipped to `[0, 255]`.
- Arrays with 4 channels drop alpha before luma conversion.

### 4.2 `decode_image_bytes`

```python
with Image.open(io.BytesIO(data)) as im:
    im = ImageOps.exif_transpose(im)
    gray = im.convert("L")
    gray_array = to_gray_uint8(np.asarray(gray))
    if include_color:
        rgb_array = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return gray_array, rgb_array
    return gray_array
```

`ImageOps.exif_transpose` applies the EXIF orientation so the image is upright. The grayscale image is what thresholding uses. The RGB source is retained for segmentation.

### 4.3 `encode_png_base64`

- Converts booleans to `0/255`.
- Clips and rounds non-`uint8` arrays.
- Accepts 2-D grayscale or 3-D RGB/RGBA.
- Saves PNG into a `BytesIO` buffer.
- Returns a raw base64 string with no `data:` prefix.

### 4.4 Colormaps

`SUPPORTED_COLORMAPS`:

```python
("gray", "viridis", "nipy_spectral", "turbo", "magma", "Reds")
```

`apply_colormap(arr, cmap, vmin, vmax)`:

- Computes `lo`/`hi` from `vmin`/`vmax` or the data.
- Normalizes to `[0, 1]`.
- For `gray`, returns `uint8` grayscale.
- For other colormaps, uses `matplotlib.colormaps[cmap]` and returns RGB `uint8`.

`render_colormap_base64(...)` applies the colormap, optionally overlays region boundaries, and encodes the result as base64 PNG.

Boundary overlay logic:

- A pixel is marked when its top or left neighbor has a different label; equivalently, the lower/right pixel of each label edge is painted.
- The overlay color is black on bright pixels and white on dark pixels, based on luminance:

```text
0.2126 R + 0.7152 G + 0.0722 B
```

This keeps boundaries visible on any colormap.

### 4.5 Histogram and CDF

- `compute_histogram(img)` returns 256 integer counts.
- `compute_cdf(img)` returns the normalized cumulative histogram in `[0, 1]`.

These are used by the frontend charts and by Adaptive diagnostics.

### 4.6 JSON safety

`to_json_safe(value)` recursively converts:

- NumPy arrays to lists.
- NumPy booleans/integers/floats to Python types.
- `NaN` and `Infinity` to `None`.

`sanitize_meta(meta)` removes the raw `diagnostics` dictionary and converts the rest to JSON-safe values. The router separately builds the diagnostics it wants to expose.

### 4.7 Curated synthetic samples

`backend/thresholding/samples.py` generates two deterministic 640×480 studies. Both are procedural, so they need no external image assets, and both use seeded NumPy/Pillow drawing so every request is reproducible.

**Nocturne (`make_thresholding_sample`)** is a grayscale composition built around:

- a vertical sky gradient and a broad moon glow,
- seeded stars, soft cloud veils, and a bright moon disc with craters,
- three layered mountain ridges with rim light and texture,
- a water surface with a moon reflection, horizontal ripples, and bright dashes,
- a distant lantern boat, birds, and fine foreground reeds,
- Gaussian film grain and a vignette.

The wide intensity range, uneven illumination, and thin reeds stress global thresholding; the water ripples, clouds, and grass blades stress local thresholding.

**Koi Garden (`make_segmentation_sample`)** is an RGB composition built from:

- a deep teal water gradient with sunlight and low-opacity ripple arcs,
- overlapping lily pads with shadows, slits, veins, and highlights,
- three koi with clipped body markings, translucent fins, flowing tails, and eyes,
- cream, blush, and gold water-lily flowers,
- edge reeds, loose leaves, bubbles, film grain, and a vignette.

Its teal, green, orange, cream, and pink regions give K-Means, Mean Shift, Region Growing, and Agglomerative clustering distinct segments to discover. `make_sample(kind)` returns the grayscale image, an optional RGB source, and the display filename; `make_test_image()` remains as a backward-compatible alias for Nocturne.

---

## 5. Thresholding common machinery

All four thresholding families share the same tiling and histogram helpers.

### 5.1 `_hist256`

```python
np.bincount(img.ravel(), minlength=256).astype(np.float64)
```

A 256-bin histogram of a `uint8` image.

### 5.2 `_fold_hists`

`_fold_hists(hists, bins)` re-bins `(N, 256)` histograms into `(N, bins)` equal-width bins.

Mapping:

```text
level v → bin (v * bins) // 256
```

The implementation builds a `256 × bins` fold matrix and multiplies the histogram matrix by it. `bins=256` returns the input unchanged.

### 5.3 `_edge_to_threshold`

A bin boundary `b` means class 0 is bins `< b` and class 1 is bins `>= b`. The function converts that boundary to the highest intensity in the lower class:

```text
T = ceil(b * 256 / bins) - 1
```

For `bins=256`, this is simply `b - 1`.

### 5.4 `_tile_layout`

`_tile_layout(H, W, window, overlap)` computes the local-method tile geometry.

Steps:

1. `window = max(8, window)`.
2. `overlap` is clipped to `[0, 0.9]`.
3. The number of cells per tile is `m = round(1 / (1 - overlap))`.
4. `m` is capped at `window // 8`.
5. The cell size is `s = round(window / m)`.
6. For each axis:
   - `g = ceil(n / s)` cells.
   - Each tile covers `m` consecutive cells.
   - Border tiles are clipped to the image.
   - Tile centers are computed as `(p0 + p1 - 1) / 2`.
   - Interpolation indices and weights are precomputed.

Because `m` is an integer, the effective overlap is quantized:

```text
overlap_effective = 1 - 1/m
```

This is why the API documentation says overlap is quantized.

### 5.5 `_interp_axis` and `_interp_to_image`

`_interp_axis(centres, n)` returns:

- lower index `i0`,
- upper index `i1`,
- interpolation weight `t`,

for every pixel position between sorted tile centers. Positions outside the sampled range are clamped to the first or last center.

`_interp_to_image(grid, lay)` turns a `(gy, gx)` grid of per-tile values into an `(H, W)` map. It performs separable bilinear interpolation:

1. interpolate along rows,
2. interpolate along columns.

The result is `float32`.

### 5.6 `_tile_histograms`

This function computes the histogram of every tile window efficiently.

1. Each pixel is assigned to a cell:

   ```text
   cell_id = (y // s) * gx + (x // s)
   ```

2. A single `bincount` over `cell_id * 256 + intensity` builds `(gy, gx, 256)` cell histograms.
3. A 2-D prefix sum over cells allows any `m × m` tile window to be computed as a sum/difference of four prefix values.
4. The result is `(gy * gx, 256)` float64 histograms in row-major tile order.

This avoids looping over tiles and pixels in Python.

### 5.7 `_hist_std`

Computes the intensity standard deviation of each histogram:

```text
mean = Σ v·p(v)
std  = sqrt(Σ v²·p(v) - mean²)
```

Negative values from floating-point error are clamped to zero.

### 5.8 `_tile_setup`

Returns:

- the layout,
- the tile histograms,
- a boolean `valid` array where `std >= min_std`.

Tiles with too little contrast are marked invalid. Local algorithms use the global threshold for those tiles.

### 5.9 `_local_meta`

Builds the common metadata dictionary for local methods:

- method name
- mode `"local"`
- requested window
- effective window
- stride
- effective overlap
- tile grid shape
- number of tiles
- number of fallback tiles
- `min_std`
- `C`
- global fallback threshold(s)
- threshold map minimum/mean/maximum

### 5.10 `_render_classes`

For multi-class outputs:

- computes class counts and sums,
- computes class means,
- if `output == "means"`, paints each label with its class mean,
- otherwise paints class `i` with evenly spaced gray levels:

  ```text
  round(i * 255 / (K - 1))
  ```

Returns the rendered image and the class means.

### 5.11 `_gaussian_kernel_1d`

Builds a normalized 1-D Gaussian kernel.

If `sigma <= 0`, it reproduces OpenCV's default sigma formula:

```text
sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
```

For sizes 3, 5, and 7 it uses the exact small-kernel values OpenCV uses. Otherwise it evaluates:

```text
g(x) = exp(-x² / (2σ²))
```

and normalizes so the sum is 1.

This helper is reused by Adaptive thresholding and by segmentation's `gaussian_smooth`.

---

## 6. Optimal iterative intermeans

Files:

- `backend/thresholding/optimal.py`
- exposed through `thresholding_core.py` for backward compatibility

### 6.1 Idea

The optimal/intermeans method finds a threshold by repeatedly splitting the histogram into two classes and moving the threshold to the midpoint of the two class means.

Algorithm:

1. Choose an initial threshold `T`.
2. Class 0 = pixels with intensity `<= floor(T)`.
3. Class 1 = the rest.
4. Compute the mean of each class, `m0` and `m1`.
5. Set `T_new = (m0 + m1) / 2`.
6. Stop when `|T_new - T| < tol`.

If one class is empty, the iteration is re-seeded with the overall mean.

### 6.2 `_intermeans_batch`

Processes `N` histograms at once.

Inputs:

- `hists`: `(N, 256)`
- `init_mode`: `"mean"`, `"median"`, `"midpoint"`, `"manual"`
- `init_value`: used only for manual mode
- `tol`
- `max_iter`

Precomputation:

```text
c_n = cumulative counts
c_m = cumulative intensity sums
total = total pixel count
mu = overall mean
```

Initialization:

- `mean`: `T = mu`
- `median`: first level where cumulative count reaches half the total
- `midpoint`: `(min_nonzero + max_nonzero) / 2`
- `manual`: `T = init_value`

Each iteration:

```text
k   = clip(floor(T), 0, 255)
w1  = c_n[k]
w2  = total - w1
m1  = c_m[k]
T_new = 0.5 * (m1 / w1 + (total_sum - m1) / w2)
```

If `w1 == 0` or `w2 == 0`, `T_new` is reset to the overall mean.

Converged histograms are frozen. The function returns:

- final thresholds `T`,
- trajectory `(iterations + 1, N)`,
- iteration counts,
- convergence flags.

### 6.3 `optimal_threshold` (global)

```python
optimal_threshold(img, init_mode="mean", init_value=128.0, tol=0.5, max_iter=100)
```

- Converts to grayscale `uint8`.
- Runs `_intermeans_batch` on one histogram.
- Produces `255` where `img > T`, else `0`.
- Metadata:
  - `method: "optimal_iterative"`
  - `mode: "global"`
  - `threshold`
  - `init_value` (the actual first value)
  - `iterations`
  - `converged`
  - `tol`
  - `history`

### 6.4 `optimal_threshold_local`

```python
optimal_threshold_local(img, window=64, overlap=0.5,
                        init_mode="mean", init_value=128.0,
                        tol=0.5, max_iter=100,
                        min_std=8.0, C=0.0)
```

Steps:

1. Build tile layout and histograms.
2. Compute the global threshold.
3. Fill every tile threshold with the global value.
4. Run intermeans only on valid tiles (`std >= min_std`).
5. Bilinearly interpolate tile thresholds into a smooth `T(x, y)` map.
6. Subtract `C` from the map.
7. Output `255` where `img > T(x, y) - C`.

Metadata includes the common local fields plus:

- `mean_iterations`
- `diagnostics.threshold_map`
- `diagnostics.tile_thresholds`
- `diagnostics.tile_valid`

### 6.5 Parameters that affect this method

| Parameter | Effect |
|---|---|
| `init_mode` | How the first threshold is chosen |
| `init_value` | Manual starting threshold |
| `tol` | Convergence tolerance |
| `max_iter` | Maximum iterations |
| `window` | Tile size for local mode |
| `overlap` | Tile overlap for local mode |
| `min_std` | Low-contrast tile fallback threshold |
| `C` | Bias subtracted from the local threshold map |

---

## 7. Otsu thresholding

File: `backend/thresholding/otsu.py`

### 7.1 Idea

Otsu chooses the threshold that maximizes between-class variance. For a threshold `t`:

```text
ω0(t) = P(intensity <= t)
ω1(t) = 1 - ω0(t)
μ0(t) = mean of class 0
μ1(t) = mean of class 1
σ_b²(t) = ω0(t) · ω1(t) · (μ0(t) - μ1(t))²
```

The selected threshold is `argmax σ_b²(t)`.

### 7.2 `_otsu_batch`

Inputs: `(N, 256)` histograms and `bins`.

Steps:

1. Fold histograms to `bins`.
2. Normalize each histogram to probabilities.
3. Compute cumulative probability `omega`.
4. Compute cumulative first moment `mu`.
5. `mu_t` is the total mean.
6. For every candidate `t`:

   ```text
   denom   = omega * (1 - omega)
   numerator = (mu_t * omega - mu)²
   sigma_b = numerator / denom
   ```

   The division is guarded so empty classes produce zero instead of `NaN`.

7. `k = argmax(sigma_b)`.
8. `T = _edge_to_threshold(k + 1, bins)`.
9. `sigma_total = Σ p(v) · (v - mu_t)²`.

Returns thresholds, the full `sigma_b` curve, and total variance.

### 7.3 `otsu_threshold` (global)

```python
otsu_threshold(img, bins=256)
```

- Converts to grayscale.
- Clips `bins` to `[2, 256]`.
- Runs `_otsu_batch` on one histogram.
- Outputs `255` where `img > T`.
- Metadata:
  - `threshold`
  - `bins`
  - `between_class_variance`
  - `separability = best_sigma_b / sigma_total`
  - diagnostics: candidate thresholds and `sigma_b` curve

### 7.4 `otsu_threshold_local`

```python
otsu_threshold_local(img, window=64, overlap=0.5, bins=256,
                     min_std=8.0, C=0.0)
```

Steps:

1. Build tile histograms.
2. Compute global Otsu threshold.
3. Use it as fallback for invalid tiles.
4. Run Otsu on valid tiles.
5. Interpolate tile thresholds.
6. Subtract `C`.
7. Threshold the image against the map.

Metadata includes the common local fields plus `bins` and diagnostics.

### 7.5 Parameters

| Parameter | Effect |
|---|---|
| `bins` | Histogram quantization; fewer bins is faster but less precise |
| `window` | Tile size for local mode |
| `overlap` | Tile overlap |
| `min_std` | Low-contrast fallback |
| `C` | Bias on the local threshold map |

---

## 8. Spectral / multi-level Otsu

File: `backend/thresholding/spectral.py`

### 8.1 Idea

Multi-level Otsu generalizes Otsu to `K` classes. It finds `K - 1` thresholds that maximize the sum of between-class variances (equivalently, minimize within-class variance).

The implementation uses dynamic programming over histogram bin boundaries.

### 8.2 `_multiotsu_bounds`

Inputs:

- `hists`: `(N, bins)`
- `K`: number of classes
- `mem_budget`: approximate memory budget for the DP

Precomputation:

```text
p = normalized histogram
P[j] = mass of bins < j
S[j] = first moment of bins < j
```

For a class covering bins `[i, j)`:

```text
W(i, j) = P[j] - P[i]
M(i, j) = S[j] - S[i]
score(i, j) = M(i, j)² / W(i, j)
```

`score` is the between-class variance contribution of that class. Empty classes are excluded by `W > 1e-12`.

DP:

- `dp` for one class on `[0, j)` is `score[:, 0, :]`.
- For each additional class:

  ```text
  cand[n, i, j] = dp[n, i] + score[n, i, j]
  dp[n, j] = max_i cand[n, i, j]
  ```

- Backpointers record the best `i` for each `j`.
- After `K` classes, the boundaries are reconstructed backwards from `j = bins`.

The final between-class variance is adjusted by subtracting the total variance term.

Tiles are processed in memory-bounded chunks because the DP table is `O(bins²)`.

### 8.3 `spectral_threshold` (global)

```python
spectral_threshold(img, n_classes=3, bins=256, output="levels")
```

Steps:

1. Convert to grayscale.
2. Build a 256-bin histogram and fold it to `bins`.
3. Count populated bins.
4. If fewer than 2 populated bins, return a constant image.
5. `K = max(2, min(n_classes, populated_bins))`.
6. Run `_multiotsu_bounds`.
7. Convert bin boundaries to intensity thresholds.
8. Build a lookup table from intensity to class label:

   ```python
   lut = np.searchsorted(thr, levels, side="left")
   labels = lut[img]
   ```

9. Render class levels or class means.
10. Compute separability.

Metadata:

- `thresholds`
- `n_classes`
- `requested_classes`
- `bins`
- `between_class_variance`
- `separability`
- `class_means`
- diagnostics with integer labels

### 8.4 `spectral_threshold_local`

```python
spectral_threshold_local(img, n_classes=3, window=64, overlap=0.5,
                         bins=64, min_std=8.0, C=0.0,
                         output="levels")
```

Steps:

1. Compute the global spectral result first.
2. Build tile histograms.
3. Mark a tile valid only if:
   - its standard deviation is at least `min_std`, and
   - it has at least `K` populated bins.
4. Initialize every tile's thresholds to the global thresholds.
5. Run the DP on valid tiles.
6. Interpolate each of the `K - 1` thresholds into its own smooth map.
7. Subtract `C` from each map.
8. Label each pixel by the number of threshold maps it exceeds:

   ```text
   label = Σ_i (img > T_i(x, y) - C)
   ```

9. Render levels or means.

Metadata includes:

- `thresholds` (mean of each threshold map)
- `n_classes`
- `requested_classes`
- `bins`
- `class_means`
- diagnostics with labels, threshold maps, tile thresholds, and valid tiles

### 8.5 Parameters

| Parameter | Effect |
|---|---|
| `n_classes` | Number of classes `K`; produces `K - 1` thresholds |
| `bins` | Global histogram bins |
| `local_bins` | Per-tile histogram bins for local mode; DP cost grows with `bins²` |
| `output` | `"levels"` = evenly spaced gray; `"means"` = class mean intensity |
| `cmap` | Colormap for the rendered output |
| `window` | Tile size for local mode |
| `overlap` | Tile overlap |
| `min_std` | Low-contrast fallback |
| `C` | Bias on each threshold map |

### 8.6 Why dynamic programming?

A brute-force search over `K - 1` thresholds would be combinatorial. The DP exploits the fact that the score of a class depends only on its start and end bin, so the optimal partition can be built incrementally in `O(K · bins²)` time.

---

## 9. Adaptive mean/Gaussian thresholding

File: `backend/thresholding/adaptive.py`

### 9.1 Idea

Adaptive thresholding compares each pixel to a local statistic:

```text
output = 255 if img > local_statistic - C else 0
```

The statistic can be:

- arithmetic mean,
- Gaussian-weighted mean.

Global mode uses one window covering the whole image. Local mode uses a sliding window around each pixel.

### 9.2 `adaptive_threshold_global`

```python
adaptive_threshold_global(img, C=5.0, method="mean", sigma=0.0)
```

Mean method:

```text
stat = mean(img)
```

Gaussian method:

- If `sigma <= 0`, use `sy = (H - 1) / 6` and `sx = (W - 1) / 6`.
- Build centered 1-D Gaussian weights `wy` and `wx`.
- Compute:

  ```text
  stat = (wy @ img @ wx) / (sum(wy) * sum(wx))
  ```

Then:

```text
T = stat - C
out = 255 where img > T
```

Metadata includes method, threshold, statistic, `C`, and sigma.

### 9.3 `adaptive_threshold_local`

```python
adaptive_threshold_local(img, window=31, C=5.0, method="mean",
                         sigma=0.0, pad_mode="edge")
```

Steps:

1. Force `window` to be odd and at least 3.
2. `r = window // 2`.
3. Pad the image with `np.pad(..., mode=pad_mode)`.
4. Compute the local statistic:
   - Mean: integral image, then sum/difference of four corners divided by `window²`.
   - Gaussian: separable convolution with `_gaussian_kernel_1d`.
5. `thr_map = local - C`.
6. `out = 255 where img > thr_map`.

Metadata includes:

- effective window
- `C`
- sigma used
- padding mode
- threshold min/mean/max
- diagnostics with the threshold map

### 9.4 Parameters

| Parameter | Effect |
|---|---|
| `C` | Bias subtracted from the local statistic; larger `C` makes foreground selection stricter |
| `method` | `"mean"` or `"gaussian"` |
| `sigma` | Gaussian spread; `0` selects the automatic value |
| `window` | Sliding-window size; forced odd and at least 3 |
| `pad_mode` | `"edge"` or `"reflect"` for border handling |

### 9.5 Why integral images?

For the mean method, the sum over a `k × k` window can be computed in constant time from a summed-area table:

```text
sum = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
```

This makes the local mean `O(N)` regardless of window size.

---

## 10. Master comparison engine

File: `backend/thresholding/comparison.py`

### 10.1 Purpose

The comparison engine runs the custom algorithms and equivalent library implementations, then measures:

- execution time,
- percentage of identical pixels,
- mean per-class IoU.

It produces the data behind the Master Comparison page.

### 10.2 `time_call`

```python
time_call(fn, *args, repeats=1, **kwargs)
```

Runs the function `repeats` times and returns:

- the last result,
- the best elapsed time in milliseconds.

Best-of-repeats reduces noise from scheduling and warm-up.

### 10.3 `_agreement`

```python
_agreement(a, b)
```

Returns:

- percentage of identical pixels,
- mean IoU across all labels present in either image.

For each label `c`:

```text
IoU(c) = |A_c ∩ B_c| / |A_c ∪ B_c|
```

### 10.4 `_fmt`, `_tile_txt`, `_lib_tile_grid`, `_lib_local_result`

- `_fmt` formats threshold values for display.
- `_tile_txt` reports mean per-tile thresholds and how many tiles were valid.
- `_lib_tile_grid` runs a library threshold function on every valid tile in a Python loop.
- `_lib_local_result` interpolates library tile thresholds with the same tiling machinery and builds integer labels.

This ensures the library comparison uses the same local tiling and interpolation strategy as the custom code.

### 10.5 What is compared

| Family | Custom | Library reference |
|---|---|---|
| Optimal | Global intermeans | `skimage.filters.threshold_isodata` |
| Optimal | Local intermeans per tile | ISODATA per tile |
| Otsu | Global Otsu | `cv2.threshold(..., THRESH_OTSU)` and `skimage.filters.threshold_otsu` |
| Otsu | Local Otsu per tile | OpenCV Otsu per tile and skimage Otsu per tile |
| Spectral | Global multi-Otsu | `skimage.filters.threshold_multiotsu` |
| Spectral | Local multi-Otsu per tile | `threshold_multiotsu` per tile |
| Adaptive | Global mean/Gaussian | OpenCV parts assembled into a reference |
| Adaptive | Local mean/Gaussian | `cv2.adaptiveThreshold` |
| Adaptive | Local mean/Gaussian | `skimage.filters.threshold_local` with `sigma=(w-1)/6`, reflect border |

### 10.6 `run_comparison`

Inputs:

- grayscale image
- `n_classes`
- `window`
- `overlap`
- `min_std`
- `adaptive_window`
- `C`
- `method`
- `local_bins`
- `repeats`

It builds a tile layout once, runs every comparison, and returns rows containing:

- family and mode
- display tag/name
- custom and library images
- custom and library label images
- threshold text
- custom and library timings
- agreement percentage
- mean IoU
- library name
- explanatory note

The router then converts these rows into the API response:

- `global_vs_local` items
- `custom_vs_library` items
- `charts`
- `summary_tables`

### 10.7 Parameters

| Parameter | Effect |
|---|---|
| `n_classes` | Spectral classes; capped at 4 for the comparison endpoint |
| `window` | Tile size for tiled local methods |
| `overlap` | Tile overlap |
| `min_std` | Low-contrast fallback |
| `local_bins` | Local spectral histogram bins |
| `adaptive_window` | Sliding window for adaptive local |
| `C` | Adaptive bias |
| `method` | Adaptive mean or Gaussian |
| `repeats` | Timing repeats; best-of-repeats |

### 10.8 Notes on numerical agreement

The comparison is not expected to be 100% identical in every case:

- OpenCV may round local means to integers.
- OpenCV and skimage handle equality at the threshold differently in some paths.
- skimage multi-Otsu bins by the tile's own min/max range, so thresholds can differ by a bin.
- Library local methods do not expose the same threshold map.

The notes in each row explain these differences.

---

## 11. Segmentation feature extraction

File: `backend/segmentation/common.py`

### 11.1 `is_effectively_grayscale`

Returns true if:

- the image is 2-D, or
- it has one channel, or
- its RGB channels are equal within `tol` (default 1).

This drives `feature_mode="auto"`.

### 11.2 `extract_features`

```python
extract_features(image, feature_mode="auto",
                 gray_feature_type="intensity_position",
                 rgb_feature_type="RGB",
                 lambda_pos=0.5,
                 normalize_intensity=True)
```

#### Grayscale path

The image is converted to `uint8` grayscale, then to `float32`.

If `normalize_intensity=True`, divide by 255.

Feature types:

- `only_intensity`: returns `(H, W, 1)` containing intensity.
- `intensity_position`: returns `(H, W, 3)` containing:
  - intensity,
  - normalized row position × `lambda_pos`,
  - normalized column position × `lambda_pos`.

The position features are:

```text
y_pos = y / (H - 1) * lambda_pos
x_pos = x / (W - 1) * lambda_pos
```

This lets K-Means prefer spatially compact clusters when `lambda_pos > 0`.

#### Color path

If the input is grayscale but color mode is forced, it is repeated into three channels.

The image must be `uint8` RGB.

- `RGB`: divide by 255 if normalized.
- `LAB`: convert with `cv2.cvtColor` from RGB to LAB. If normalized, the input is scaled to `[0, 1]` first; otherwise the `uint8` image is converted and cast to `float32`.

### 11.3 `reconstructed_image`

Converts algorithm output feature vectors back to a displayable `uint8` image:

- Grayscale: take channel 0; multiply by 255 if normalized; clip.
- RGB: multiply by 255 if normalized; clip.
- LAB: convert back to RGB; multiply by 255 if normalized; clip.

### 11.4 `appearance_channels`

Region Growing and Agglomerative do not use the position channels. They use only appearance:

- first channel for grayscale,
- first three channels for color.

`appearance_channels(features, is_grayscale)` returns that slice.

### 11.5 `gaussian_smooth`

A separable edge-padded Gaussian blur written with NumPy:

1. `radius = ceil(3 * sigma)`.
2. Build a 1-D kernel with `_gaussian_kernel_1d`.
3. For each axis:
   - pad with `edge` mode,
   - accumulate shifted slices weighted by the kernel.

This is used by Region Growing before growing regions.

### 11.6 Label helpers

- `relabel_consecutive`: maps used labels to `0..R-1`, preserving `-1` for unreached pixels.
- `label_boundaries`: marks both sides of every horizontal or vertical label edge.
- `paint_with_means`: paints each labeled pixel with the mean appearance of its region. Unlabeled pixels stay black.
- `validate_finite_features`: rejects `NaN`/`Inf`.

### 11.7 Feature parameters

| Parameter | Effect |
|---|---|
| `feature_mode` | `"auto"`, `"grayscale"`, or `"color"` |
| `gray_feature_type` | `"only_intensity"` or `"intensity_position"` |
| `rgb_feature_type` | `"RGB"` or `"LAB"` |
| `lambda_pos` | Weight of normalized position features for grayscale |
| `normalize_intensity` | Scale intensity/RGB features to `[0, 1]` |

---

## 12. K-Means

File: `backend/segmentation/kmeans.py`

### 12.1 Idea

K-Means partitions `N` feature vectors into `K` clusters by alternating:

1. assign each point to the nearest centroid,
2. move each centroid to the mean of its assigned points.

The implementation supports four distance metrics and several production safeguards.

### 12.2 Helper functions

#### `_simple_random_init`

Chooses `n_clusters` distinct samples at random as initial centroids. Returns `float64` copies.

The backend validates `n_clusters <= N`, so it does not need the notebook's `replace=True` fallback.

#### `_compute_mahalanobis_inv_cov`

```text
cov = covariance(features)
inv_cov = pinv(cov + 1e-6 * I)
```

If there is at most one sample, returns the identity matrix.

#### `_normalize_rows`

Divides each row by its L2 norm, with an epsilon guard.

#### `_compute_distances`

- Euclidean: `||x - c||₂`
- Manhattan: `Σ |x - c|`
- Cosine: `1 - normalized_dot(x, c)`, clipped to `[0, 2]`
- Mahalanobis: `sqrt((x - c)ᵀ Σ⁻¹ (x - c))`

#### `_assign_labels`

Computes distances in chunks. The chunk size is:

```text
max(1, 1_000_000 // (K * D))
```

This bounds the temporary `(chunk, K, D)` array.

Returns the nearest label and nearest distance for every point.

### 12.3 `kmeans_segment`

```python
kmeans_segment(features, n_clusters=4, similarity_metric="Euclidean",
               max_iter=100, tol=1e-4, random_state=42,
               return_centroid_image=True)
```

Validation:

- features must be a non-empty NumPy array,
- 2-D `(N, D)` or 3-D `(H, W, D)`,
- `n_clusters >= 1`,
- `max_iter >= 1`,
- `tol >= 0`,
- `random_state >= 0` or `None`,
- `n_clusters <= N`,
- all features finite.

Initialization:

- Reshape to `(N, D)`.
- Compute inverse covariance if Mahalanobis.
- Normalize rows if Cosine.
- Create `np.random.default_rng(random_state)`.
- Pick random centroids.

Iteration:

1. Assign labels and nearest distances.
2. For each cluster:
   - If non-empty:
     - Manhattan → median.
     - Cosine → normalized mean.
     - Otherwise → arithmetic mean.
   - If empty:
     - Pick the point farthest from its current centroid.
     - Make it the new centroid.
     - Mark its distance as `-inf` so it is not chosen twice.
3. Compute the maximum centroid shift.
4. Stop when `shift <= tol`.

Result:

- `labels` reshaped to the original spatial shape,
- `centroids`,
- `n_iter`,
- `n_clusters`,
- `similarity_metric`,
- `max_iter`,
- `tol`,
- `random_state`,
- `reconstructed` if requested.

### 12.4 Parameters

| Parameter | Effect |
|---|---|
| `n_clusters` | Number of clusters `K` |
| `similarity_metric` | Euclidean, Mahalanobis, Cosine, or Manhattan |
| `max_iter` | Maximum iterations |
| `tol` | Maximum centroid shift allowed for convergence |
| `random_state` | Seed for reproducible initialization |

---

## 13. Mean Shift

File: `backend/segmentation/mean_shift.py`

### 13.1 Idea

Mean Shift finds density modes in a joint spatial/range feature space. Each seed moves uphill in the Gaussian-smoothed density until it converges. Nearby modes are merged, and every pixel is assigned to its nearest mode.

### 13.2 `_effective_seed_stride`

The seed grid is capped at `_MAX_SEEDS = 4096`.

If the requested stride produces too many seeds, the function finds the smallest larger stride that keeps the count under the cap. It uses a doubling search followed by binary search.

### 13.3 `_merge_modes`

Modes are processed sequentially. A new mode is skipped if it is within both:

- `radius_s` in spatial space, and
- `radius_r` in range space,

of an already accepted mode.

Default radii are `0.5 * h_s` and `0.5 * h_r`.

### 13.4 `mean_shift`

```python
mean_shift(feats, is_grayscale,
           gray_feature_type="intensity_position",
           h_s=8.0, h_r=0.2,
           max_iter=10, tol=1e-3, seed_stride=20,
           merge_radius_s=None, merge_radius_r=None)
```

Validation:

- features must be `(H, W, D)`,
- `h_s > 0`, `h_r > 0`,
- `max_iter >= 1`,
- `seed_stride >= 1`,
- `tol >= 0`,
- all features finite.

Appearance channels:

- grayscale → first channel,
- color → first three channels.

Seed grid:

```text
y_seeds = 0, stride, 2*stride, ...
x_seeds = 0, stride, 2*stride, ...
```

`_effective_seed_stride` may increase the stride.

Work estimate:

```text
seeds * max_iter * patch_area + H * W * seeds
```

If it exceeds `3_600_000_000`, the request is rejected.

For each seed:

1. Current spatial position = seed position.
2. Current range value = appearance at the seed.
3. For up to `max_iter`:
   - Extract a patch of radius `ceil(2 * h_s)`.
   - Compute Gaussian weights:

     ```text
     w = exp(-||Δs||² / (2 h_s²) - ||Δr||² / (2 h_r²))
     ```

   - Compute the weighted mean of spatial and range values.
   - Compute normalized steps:

     ```text
     step_s = ||Δs|| / h_s
     step_r = ||Δr|| / h_r
     ```

   - Stop when `max(step_s, step_r) < tol`.

After all seeds, merge modes.

Pixel assignment:

- Build normalized mode features `(s / h_s, r / h_r)`.
- Build a `scipy.spatial.cKDTree`.
- For every pixel, query the nearest mode in chunks of 8192.
- Compact used labels.
- Order modes by appearance values, then spatial position.
- Remap labels to the ordered mode IDs.

Result:

- `labels`
- `reconstructed = modes_r[labels]`
- `modes_s`
- `modes_r`
- `mode_count`
- `seed_count`
- `effective_seed_stride`
- `seed_stride`
- `h_s`
- `h_r`
- `tol`
- `merge_radius_s`
- `merge_radius_r`
- `max_iter`
- `max_seed_iterations`

### 13.5 Parameters

| Parameter | Effect |
|---|---|
| `h_s` | Spatial bandwidth in pixels |
| `h_r` | Range/appearance bandwidth |
| `max_iter` | Maximum mode-seeking iterations per seed |
| `tol` | Normalized step tolerance |
| `seed_stride` | Seed spacing; may be increased to respect the 4096-seed cap |
| `merge_radius_s` | Spatial mode-merge radius; defaults to `0.5 * h_s` |
| `merge_radius_r` | Range mode-merge radius; defaults to `0.5 * h_r` |

### 13.6 Why the caps exist

Mean Shift is expensive because every seed performs several neighborhood queries. Without caps, a large image with a small stride and large bandwidth could allocate huge temporary arrays or run for a very long time. The seed cap and work budget keep the endpoint responsive.

---

## 14. Region Growing

File: `backend/segmentation/region_growing.py`

### 14.1 Idea

Region Growing starts from seed pixels and expands regions to neighboring pixels that are sufficiently similar to a reference value.

Reference modes:

- `region_mean`: running mean of the region.
- `seed`: the original seed value.
- `neighbor`: the pixel that is currently being expanded from.

### 14.2 `_grow`

```python
_grow(app, labels, sums, counts, seeds, threshold, offsets, compare)
```

- `labels` starts at `-1` for unlabeled pixels.
- Each seed gets its own label.
- A queue holds `(y, x, label)`.
- For each popped pixel, inspect its neighbors.
- If a neighbor is unlabeled:
  - choose the reference based on `compare`,
  - compute Euclidean distance in appearance space,
  - if `distance <= threshold`, label it, update sums/counts, and enqueue it.

All seeds in the list grow simultaneously with one queue.

### 14.3 `_merge_small_regions`

Automatic mode can produce many tiny regions. This function merges regions smaller than `min_size` into their most similar touching region.

Steps:

1. Compute region sizes and sums.
2. Build adjacency sets from right and bottom neighbors.
3. Use a union-find structure.
4. Put all small regions in a min-heap by size.
5. Pop the smallest region.
6. Find its touching roots.
7. Compute its mean appearance.
8. Choose the touching region with the closest mean.
9. Merge into it.
10. Update sums, sizes, and adjacency.
11. If the merged region is still small, push it back.
12. Relabel consecutively.

### 14.4 `region_growing_segment`

```python
region_growing_segment(feats, is_grayscale,
                       threshold=0.08,
                       seeds=None,
                       connectivity=8,
                       compare="region_mean",
                       min_region_size=100,
                       smooth_sigma=1.0)
```

Validation:

- features must be `(H, W, C)`,
- finite,
- `threshold >= 0`,
- `connectivity` is 4 or 8,
- `compare` is one of the three modes,
- `min_region_size >= 0`,
- `smooth_sigma >= 0`.

Steps:

1. Select appearance channels.
2. Optionally Gaussian-smooth.
3. Choose 4 or 8 neighbor offsets.
4. Initialize labels to `-1`.

Interactive mode (`seeds` non-empty):

- Clip seeds to image bounds.
- Grow all seeds.
- Unreached pixels stay `-1`.

Automatic mode (`seeds` empty or `None`):

- Scan rows and columns.
- Every unlabeled pixel becomes a new seed.
- Grow that region.
- Continue until all pixels are labeled.
- Merge small regions.

Finally:

- relabel consecutively,
- reconstruct by painting region means,
- compute boundaries,
- return metadata.

Metadata:

- `seeds`
- `seed_mode` (`"interactive"` or `"automatic"`)
- `n_seeds` (0 in automatic mode)
- `n_regions`
- `threshold`
- `connectivity`
- `compare`
- `smooth_sigma`
- `min_region_size`

### 14.5 Parameters

| Parameter | Effect |
|---|---|
| `threshold` | Maximum allowed distance from the reference |
| `connectivity` | 4- or 8-neighborhood |
| `compare` | `region_mean`, `seed`, or `neighbor` |
| `smooth_sigma` | Gaussian smoothing before growing; 0 disables |
| `min_region_size` | Automatic-mode merge threshold |
| `seeds` | Manual `(row, col)` seeds; empty means automatic |

### 14.6 Why automatic mode is expensive

Automatic mode may grow one region per remaining unlabeled pixel in the worst case. The 384-pixel downscale in the dispatcher keeps this bounded. Manual mode grows only the requested seeds.

---

## 15. SLIC + Agglomerative

File: `backend/segmentation/agglomerative.py`

### 15.1 Idea

Agglomerative segmentation has two stages:

1. Build SLIC superpixels.
2. Merge superpixels hierarchically into the requested number of clusters.

### 15.2 SLIC

`_slic_superpixels(app, n_superpixels=300, compactness=10.0, n_iter=10)`

SLIC places initial centers on a regular grid. For each center, it searches a `2S × 2S` window, where:

```text
S = max(2, int(sqrt(H * W / n_superpixels)))
```

Distance:

```text
D² = ||color - center_color||² + (compactness / S)² * ||position - center_position||²
```

Each pixel is assigned to the center with the smallest distance. Centers then move to the mean position and mean color of their assigned pixels. The distance map is reset every iteration, which is important: reusing it would prevent centers from moving correctly.

Pixels not reached by any window are assigned to their nearest center directly.

The function returns consecutive superpixel labels.

### 15.3 `_adjacency`

Builds a symmetric boolean matrix where two superpixels are adjacent if they touch horizontally or vertically.

### 15.4 `agglomerative_merge`

```python
agglomerative_merge(features, sizes, linkage="average",
                    n_clusters=8, distance_threshold=None,
                    adjacency=None)
```

Inputs:

- `features`: `(n, C)` cluster features,
- `sizes`: number of pixels in each superpixel,
- `linkage`: `single`, `complete`, `average`, or `ward`,
- `n_clusters`: stop when this many clusters remain,
- `distance_threshold`: optional early stop,
- `adjacency`: optional allowed-merge matrix.

Initial distances:

- Ward:

  ```text
  d(i, j) = (s_i * s_j / (s_i + s_j)) * ||x_i - x_j||²
  ```

- Other linkages:

  ```text
  d(i, j) = ||x_i - x_j||₂
  ```

Loop while more than `n_clusters` clusters remain:

1. Mask disallowed and inactive pairs with infinity.
2. Pick the minimum-cost pair.
3. Stop if no finite pair exists.
4. Stop if `distance_threshold` is set and the best cost exceeds it.
5. Update distances according to linkage:
   - Single: minimum of the two rows.
   - Complete: maximum of the two rows.
   - Average: size-weighted average.
   - Ward: merge means, recompute squared distances with the Ward formula.
6. Merge sizes, adjacency, members, and IDs.
7. Record `(id_a, id_b, cost, new_id)` in history.

Returns:

- `cluster_of`: cluster ID per input item,
- `history`: merge records.

### 15.5 `agglomerative_segment`

```python
agglomerative_segment(feats, is_grayscale,
                      n_superpixels=300,
                      compactness=10.0,
                      n_clusters=6,
                      linkage="ward",
                      distance_threshold=None,
                      adjacent_only=True,
                      pos_weight=0.0,
                      appearance_scale=None,
                      n_iter=10)
```

Steps:

1. Validate inputs.
2. Select appearance channels.
3. Choose `appearance_scale`:
   - `100.0` if the maximum appearance value is `<= 1.5` (normalized features),
   - `1.0` otherwise.
4. Scale appearance values.
5. Run SLIC.
6. Compute superpixel sizes and mean appearance.
7. Optionally append normalized position features, scaled by `pos_weight * 100`.
8. Build adjacency if `adjacent_only`.
9. Run `agglomerative_merge`.
10. Map superpixel labels to cluster labels.
11. Reconstruct by painting cluster means.
12. Return metadata.

Metadata:

- `n_superpixels`
- `n_superpixels_requested`
- `n_regions`
- `merge_history`
- `compactness`
- `n_clusters_requested`
- `linkage`
- `distance_threshold`
- `adjacent_only`
- `appearance_scale`
- `n_iter`

### 15.6 Parameters

| Parameter | Effect |
|---|---|
| `n_superpixels` | Target number of SLIC superpixels |
| `compactness` | Weight of spatial distance in SLIC |
| `n_clusters` | Target number of final clusters |
| `linkage` | `single`, `complete`, `average`, or `ward` |
| `distance_threshold` | Stop merging when the best cost exceeds this |
| `adjacent_only` | Restrict merges to touching superpixels |
| `pos_weight` | Optional position feature weight (not exposed by the API) |
| `appearance_scale` | Internal scale factor for appearance values |
| `n_iter` | SLIC iterations (not exposed by the API) |

### 15.7 Linkage intuition

- Single: can chain distant superpixels through a narrow bridge; tends to produce elongated regions.
- Complete: requires all pairs to be close; tends to produce compact regions.
- Average: compromise based on cluster sizes.
- Ward: minimizes the increase in within-cluster variance; usually produces compact, balanced regions.

---

## 16. Segmentation dispatcher

File: `backend/segmentation/dispatcher.py`

### 16.1 `_prepare_for_algorithm`

For Region Growing and Agglomerative:

- drop alpha if present,
- if the longer side exceeds 384 pixels, downscale with `cv2.INTER_AREA`,
- return the resized image, scale factor, processed height, processed width.

K-Means and Mean Shift run at the original resolution, subject to Mean Shift's 2,000,000-pixel limit.

### 16.2 `_restore_size`

Resizes labels and reconstructed images back to the original dimensions with `cv2.INTER_NEAREST`.

Nearest-neighbor is used for labels so no new label values are introduced.

### 16.3 `segment_image`

```python
segment_image(image, algorithm, feature_mode,
              gray_feature_type, rgb_feature_type,
              lambda_pos, normalize_intensity, **params)
```

Flow:

1. Validate `feature_mode`.
2. Determine grayscale/color.
3. Downscale if the algorithm is Region Growing or Agglomerative.
4. Extract features.
5. Dispatch:
   - `kmeans` → `kmeans_segment`
   - `mean_shift` → `mean_shift`
   - `region_growing` → `region_growing_segment`
   - `agglomerative` → `agglomerative_segment`
6. Build algorithm-specific metadata.
7. Convert reconstruction to a displayable image.
8. Restore labels and output to original size for the two downscaled algorithms.
9. Add common metadata:
   - algorithm
   - feature mode
   - grayscale flag
   - gray feature type
   - RGB feature type
   - lambda
   - normalization flag
   - resize scale
   - processed width/height

Region Growing special handling:

- explicit seeds are scaled by `resize_scale`,
- if `threshold` is `None`, use `0.08` for grayscale/RGB and `10.0` for LAB.

---

## 17. Frontend architecture

### 17.1 Entry point

`frontend/src/main.tsx` mounts `<App />` into the root element.

### 17.2 `App.tsx`

`App` owns most cross-page state:

- current view: `lab`, `comparison`, or `segmentation`
- current image
- threshold parameters and result
- comparison parameters and result
- running flags
- backend connection state
- dark/light theme
- upload modal and history drawer
- splash visibility
- restore token
- active history IDs
- toast notifications
- session history

View state is synchronized with the URL hash:

```text
#lab
#comparison
#segmentation
```

The hash drives `viewFromHash()`, and `window.history.replaceState` updates it when the view changes.

### 17.3 Request cancellation

`App` keeps `AbortController` references for thresholding and comparison runs. Starting a new run aborts the previous one. This prevents stale results from overwriting newer results.

`SegmentationLab` does the same for segmentation runs.

### 17.4 Threshold run flow

`runThreshold`:

1. Capture the current image.
2. Abort any previous threshold request.
3. Set running state.
4. Call `api.run(params, signal)`.
5. If the backend returns 404:
   - if the image came from a file, re-upload it,
   - if it was a sample, reload the same sample kind,
   - retry once with the new `image_id`.
6. If the request was aborted or the image changed, ignore the result.
7. Save the result.
8. Record a history entry.
9. Show errors as toasts.

### 17.5 Comparison run flow

Similar to thresholding:

- abort previous comparison,
- call `api.compare`,
- save result,
- record history,
- handle errors.

### 17.6 History

`useSessionHistory` is in-memory only. It does not use `localStorage`.

Behavior:

- New runs are coalesced by `coalesceKey`:
  - `${image_id}::${method}::${mode}` for thresholding,
  - `${image_id}::comparison` for comparison.
- At most 15 unpinned entries are kept.
- At most 25 entries can be pinned.
- Pinned entries are always kept before unpinned entries.
- `saveSnapshot` pins the active entry or creates a pinned copy.
- Restoring an entry restores the image, parameters, result, and related comparison/threshold result for the same image.

### 17.7 `ThresholdingLab`

- Shows the original grayscale image.
- Shows global and/or local outputs.
- Supports split compare between original/global, original/local, and global/local.
- Auto-runs when parameters change, with a debounce:
  - 250 ms normally,
  - 350 ms for Spectral local.
- Skips auto-run while restoring a history entry.
- Shows KPI ribbon, histogram, global diagnostics, and local diagnostics.

### 17.8 `MasterComparison`

- Controls for comparison parameters.
- Global vs local grids.
- Custom vs library grids.
- Disagreement masks.
- Benchmark charts and tables.
- Save-snapshot button.

### 17.9 `SegmentationLab`

- Algorithm cards for K-Means, Mean Shift, Region Growing, Agglomerative.
- Multiple output slots, each with its own parameters and result.
- Feature options.
- Per-algorithm parameter controls.
- Manual seed placement for Region Growing by clicking the source image.
- Output views: label map, reconstruction, split compare.
- Download and lightbox actions.
- Dirty-state indicator when parameters change after a run.

### 17.10 `services/api.ts`

A small typed wrapper around `fetch`:

```ts
const configuredBase = import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '')
const apiUrl = (path: string) => configuredBase ? `${configuredBase}${path}` : path
```

`request<T>`:

- calls `fetch`,
- converts network failures into `ApiError` with status 0,
- parses backend `detail` messages,
- throws `ApiError` for non-OK responses,
- returns parsed JSON.

Exports:

```ts
api.health()
api.sample(kind)
api.upload(file)
api.run(params)
api.compare(params)
api.segment(params)
imageSrc(base64)
```

### 17.11 `types/api.ts`

TypeScript mirrors of the backend Pydantic models:

- `Method`, `RunMode`, `SampleKind`
- `ImageAsset`
- `ThresholdParams`, `ThresholdRunResponse`
- `SegmentationAlgorithm`, `SegmentationParams`, `SegmentationResponse`
- `CompareParams`, `CompareResponse`

These types are compile-time only; runtime validation is done by Pydantic on the backend.

### 17.12 `constants/methods.ts`

Contains:

- method titles/subtitles/descriptions,
- default threshold parameters,
- default comparison parameters,
- tooltips for key parameters.

### 17.13 Layout components

- `Header.tsx`: brand/logo, navigation, upload button, curated-sample menu, theme toggle, history button.
- `ImageUploaderModal.tsx`: upload dialog.
- `HistoryDrawer.tsx`: session history list, pin/delete/restore.
- `BackendStatusBanner.tsx`: shown when the backend is unreachable.
- `SplashScreen.tsx`: canvas particle splash animation.
- `ImageLightbox.tsx`: full-screen image preview.
- `SplitCompareView.tsx`: draggable split comparison.
- `ParameterSidebar.tsx`: thresholding parameter controls.
- `KpiRibbon.tsx`, `HistogramChart.tsx`, `GlobalDiagnosticChart.tsx`, `LocalDiagnosticPanel.tsx`: thresholding diagnostics.

### 17.14 Styling

`styles.css` contains the base styles. `redesign.css` is loaded afterward and overrides the visual system. The palette is:

```text
#03071E  #370617  #6A040F  #9D0208  #DC2F02
```

The app is light-first with a dark-theme toggle via `data-theme` on the document root.

### 17.15 Splash screen and brand

`App.tsx` initializes `showSplash` to `true` and renders:

```tsx
{showSplash && <SplashScreen onDone={() => setShowSplash(false)}/>}
```

The splash therefore appears on a full page load, not on internal view changes.

`SplashScreen.tsx` is a dependency-free canvas particle animation. It has four phases:

1. `gathering` — particles fly inward and form the logo mark.
2. `formed` — the real logo image becomes visible.
3. `sliding` — the logo/wordmark lockup slides left.
4. `leaving` — the overlay fades out.

The normal timeline is:

```text
0 ms      gathering
1280 ms   formed
1480 ms   sliding
2940 ms   leaving
3490 ms   unmount
```

The canvas samples the alpha channel of `/logo-mark-light.png` at `128 × 128`, builds target points, and animates colored particles from a ring toward those targets with an ease-out cubic curve. The particle colors come from the warm end of the palette plus a near-white highlight.

Accessibility and control:

- `Skip intro` is a real button.
- Clicking anywhere on the splash also skips it.
- Skipping switches to `leaving` and unmounts after 450 ms.
- `prefers-reduced-motion: reduce` is detected with `matchMedia`; the reduced path skips the particle animation, uses a short static sequence, and CSS disables the decorative motion.
- Body scrolling is locked while the splash is mounted and restored on cleanup.

Brand assets:

- `/logo-mark-light.png` — transparent white logo mark used by the splash.
- `/favicon.png` — cropped square logo used as the browser favicon.
- `Header.tsx` uses the same brand mark for the application header.

---

## 18. Notebook-to-backend helper mapping

This section answers the question: “Are the notebook helper functions actually used?”

### 18.1 Verification method

I extracted every `def`/`class` from all code cells and counted calls inside each notebook. Every defined helper is called at least once in its own notebook. There is no dead algorithmic helper.

Then I checked where each helper went in the backend.

### 18.2 `Kmeans_MeanShift.ipynb`

| Notebook helper | Backend destination | Status |
|---|---|---|
| `is_effectively_grayscale` | `backend/segmentation/common.py` | Ported and used |
| `read_image` | `backend/thresholding/image_utils.py::decode_image_bytes` | Replaced by API decoder |
| `deal_with_grayscale` | `backend/segmentation/common.py::extract_features` | Merged into feature extraction |
| `deal_with_RGB` | `backend/segmentation/common.py::extract_features` | Merged into feature extraction |
| `extract_features` | `backend/segmentation/common.py` | Ported and used |
| `visualize_features` | Frontend / notebook only | Not imported |
| `_simple_random_init` | `backend/segmentation/kmeans.py` | Ported and used |
| `_compute_mahalanobis_inv_cov` | `backend/segmentation/kmeans.py` | Ported and used |
| `_normalize_rows` | `backend/segmentation/kmeans.py` | Ported and used |
| `_compute_distances` | `backend/segmentation/kmeans.py` | Ported and used |
| `kmeans_segment` | `backend/segmentation/kmeans.py` | Ported and used |
| `_to_display_rgb` | `backend/segmentation/common.py::reconstructed_image` | Replaced |
| `mean_shift` | `backend/segmentation/mean_shift.py` | Ported and used |

### 18.3 `Project4_RegionGrowing_Agglomerative.ipynb`

| Notebook helper | Backend destination | Status |
|---|---|---|
| `is_effectively_grayscale` | `backend/segmentation/common.py` | Ported |
| `read_image` | `decode_image_bytes` | Replaced |
| `deal_with_grayscale` | `extract_features` | Merged |
| `deal_with_RGB` | `extract_features` | Merged |
| `extract_features` | `backend/segmentation/common.py` | Ported |
| `_to_display_rgb` | `reconstructed_image` | Replaced |
| `make_synthetic` | Notebook demo only | Not imported |
| `shrink` | Dispatcher downscale logic | Concept reused |
| `get_features` | Notebook demo only | Not imported |
| `show` | Notebook demo only | Not imported |
| `overlay_boundaries` | `render_colormap_base64(boundary_overlay=True)` | Replaced |
| `show_labels` | Frontend rendering | Not imported |
| `appearance_channels` | `backend/segmentation/common.py` | Ported and used |
| `gaussian_smooth` | `backend/segmentation/common.py` | Ported and used |
| `label_boundaries` | `backend/segmentation/common.py` | Ported and used |
| `relabel_consecutive` | `backend/segmentation/common.py` | Ported and used |
| `paint_with_means` | `backend/segmentation/common.py` | Ported and used |
| `_grow` | `backend/segmentation/region_growing.py` | Ported and used |
| `_merge_small_regions` | `backend/segmentation/region_growing.py` | Ported and used |
| `region_growing_segment` | `backend/segmentation/region_growing.py` | Ported and used |
| `slic_segment` | `backend/segmentation/agglomerative.py::_slic_superpixels` | Ported and renamed |
| `_adjacency` | `backend/segmentation/agglomerative.py` | Ported and used |
| `agglomerative_merge` | `backend/segmentation/agglomerative.py` | Ported and used |
| `agglomerative_segment` | `backend/segmentation/agglomerative.py` | Ported and used |

### 18.4 `thresholding_segmentation_global_local (1).ipynb`

| Notebook helper | Backend destination | Status |
|---|---|---|
| `to_gray_uint8` | `backend/thresholding/common.py` | Ported and used |
| `_hist256` | `common.py` | Ported and used |
| `_fold_hists` | `common.py` | Ported and used |
| `_edge_to_threshold` | `common.py` | Ported and used |
| `_tile_layout` | `common.py` | Ported and used |
| `_interp_axis` | `common.py` | Ported and used |
| `_interp_to_image` | `common.py` | Ported and used |
| `_tile_histograms` | `common.py` | Ported and used |
| `_hist_std` | `common.py` | Ported and used |
| `_tile_setup` | `common.py` | Ported and used |
| `_local_meta` | `common.py` | Ported and used |
| `make_test_image` | `samples.py` / `image_utils.py` | Replaced by curated Nocturne sample; alias retained |
| `load_gray_image` | Notebook only | Not imported |
| `time_call` | `comparison.py` | Ported and used |
| `plot_histogram` | Frontend chart | Replaced |
| `diag_threshold_map` | Frontend local diagnostics | Replaced |
| `diag_row_profile` | API row profile / frontend | Replaced |
| `diag_cdf` | API diagnostics / frontend | Replaced |
| `local_summary` | API metadata | Replaced |
| `render_gl` | Frontend rendering | Replaced |
| `gl_title` | Frontend labels | Replaced |
| `make_live` | Frontend interactivity | Replaced |
| `mode_widget` | Frontend controls | Replaced |
| `local_widgets` | Frontend controls | Replaced |
| `_intermeans_batch` | `optimal.py` | Ported and used |
| `optimal_threshold` | `optimal.py` | Ported and used |
| `optimal_threshold_local` | `optimal.py` | Ported and used |
| `_diag_conv` | Frontend/API history | Replaced |
| `_render_optimal` | Frontend rendering | Replaced |
| `_otsu_batch` | `otsu.py` | Ported and used |
| `otsu_threshold` | `otsu.py` | Ported and used |
| `otsu_threshold_local` | `otsu.py` | Ported and used |
| `_diag_sigma` | API diagnostics / frontend | Replaced |
| `_render_otsu` | Frontend rendering | Replaced |
| `_multiotsu_bounds` | `spectral.py` | Ported and used |
| `_render_classes` | `spectral.py` | Ported and used |
| `spectral_threshold` | `spectral.py` | Ported and used |
| `spectral_threshold_local` | `spectral.py` | Ported and used |
| `_render_spectral` | Frontend rendering | Replaced |
| `_gaussian_kernel_1d` | `adaptive.py` / `common.py` | Ported and used |
| `adaptive_threshold_global` | `adaptive.py` | Ported and used |
| `adaptive_threshold_local` | `adaptive.py` | Ported and used |
| `_render_adaptive` | Frontend rendering | Replaced |
| `threshold_image` | `dispatcher.py` | Ported and used |
| `_agreement` | `comparison.py` | Ported and used |
| `_fmt` | `comparison.py` | Ported and used |
| `_tile_txt` | `comparison.py` | Ported and used |
| `_lib_tile_grid` | `comparison.py` | Ported and used |
| `_lib_local_result` | `comparison.py` | Ported and used |
| `run_comparison` | `comparison.py` | Ported and used |
| `_render_comparison` | Frontend comparison page | Replaced |

### 18.5 Summary

- All algorithmic helpers are ported and used.
- Notebook-only I/O, plotting, widget, and demo helpers are intentionally not imported.
- `slic_segment` is ported under a new name.
- `_to_display_rgb` is replaced by `reconstructed_image`.
- `read_image` and `deal_with_*` are replaced by the API decoder and `extract_features`.

---

## 19. From-scratch / OpenCV audit

### 19.1 Core algorithms

The following are implemented with NumPy and standard Python data structures:

- Optimal intermeans
- Otsu
- Multi-level Otsu / spectral
- Adaptive mean/Gaussian
- K-Means
- Mean Shift mode seeking
- Region Growing
- SLIC
- Agglomerative merging

### 19.2 OpenCV usage

OpenCV is imported in three backend locations.

#### `backend/thresholding/comparison.py`

Used only for benchmark references:

- `cv2.threshold(..., THRESH_OTSU)`
- `cv2.adaptiveThreshold`
- `cv2.mean`
- `cv2.getGaussianKernel`

This is exactly the “compare against OpenCV” use case.

#### `backend/segmentation/dispatcher.py`

Used for image resizing:

- `cv2.resize(..., INTER_AREA)` for downscaling,
- `cv2.resize(..., INTER_NEAREST)` for restoring labels.

These are preprocessing/postprocessing, not segmentation algorithms.

#### `backend/segmentation/common.py`

Used for color-space conversion:

- `cv2.cvtColor(RGB → LAB)`
- `cv2.cvtColor(LAB → RGB)`

This is feature conversion, not clustering.

### 19.3 SciPy usage

`backend/segmentation/mean_shift.py` uses `scipy.spatial.cKDTree` for nearest-mode assignment. The mode-seeking loop itself is NumPy from scratch. The KD-tree is a spatial index, not a segmentation algorithm.

### 19.4 No scikit-learn

The backend does not use `sklearn`. K-Means, Mean Shift, Region Growing, and Agglomerative are implemented directly.

### 19.5 Strict interpretation

If the requirement is “no OpenCV at all outside the comparison module”, then these calls must be replaced:

- `cv2.resize` → PIL resize or a NumPy/PIL implementation.
- `cv2.cvtColor` RGB/LAB → a manual conversion or PIL conversion.

That would be a behavior-affecting change and should be covered by regression tests. As written, the algorithms themselves are from scratch; OpenCV is limited to comparison and non-algorithmic preprocessing.

---

## 20. Complete parameter reference

### 20.1 Thresholding run parameters

| Parameter | Type | Default | Range | Used by | Meaning |
|---|---|---|---|---|---|
| `image_id` | string | required | cached UUID | all | Cached image |
| `method` | string | required | `optimal`, `otsu`, `spectral`, `adaptive` | all | Thresholding family |
| `mode` | string | `"both"` | `global`, `local`, `both` | all | Which mode(s) to run |
| `init_mode` | string | `"mean"` | `mean`, `median`, `midpoint`, `manual` | optimal | Initial threshold rule |
| `init_value` | number | `128.0` | `0..255` | optimal manual | Manual starting threshold |
| `tol` | number | `0.5` | `>0..100` | optimal | Convergence tolerance |
| `max_iter` | integer | `50` | `1..1000` | optimal | Maximum intermeans iterations |
| `bins` | integer | `256` | `2..256` | otsu, spectral global | Histogram bins |
| `local_bins` | integer | `64` | `2..256` | spectral local | Per-tile histogram bins |
| `n_classes` | integer | `3` | `2..8` | spectral | Number of classes |
| `output` | string | `"levels"` | `levels`, `means` | spectral | Class rendering mode |
| `cmap` | string | `"gray"` | `gray`, `viridis`, `nipy_spectral`, `turbo` | spectral | Output colormap |
| `adaptive_method` | string | `"mean"` | `mean`, `gaussian` | adaptive | Local statistic type |
| `window` | integer/null | `null` | `3..512` | local methods | Tile/sliding window size; resolves to 31 adaptive / 64 tiled |
| `overlap` | number | `0.5` | `0..0.9` | tiled local | Tile overlap fraction |
| `min_std` | number | `8.0` | `0..128` | tiled local | Low-contrast fallback |
| `C` | number/null | `null` | `-255..255` | local/adaptive | Threshold bias; resolves to 5 adaptive / 0 tiled |
| `sigma` | number | `0.0` | `0..256` | adaptive Gaussian | Gaussian spread; 0 = auto |
| `pad_mode` | string | `"edge"` | `edge`, `reflect` | adaptive local | Border padding mode |

### 20.2 Comparison parameters

| Parameter | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `image_id` | string | required | cached UUID | Cached image |
| `n_classes` | integer | `3` | `2..4` | Spectral classes |
| `window` | integer | `64` | `8..512` | Tile size |
| `overlap` | number | `0.5` | `0..0.9` | Tile overlap |
| `min_std` | number | `8.0` | `0..128` | Low-contrast fallback |
| `local_bins` | integer | `64` | `2..256` | Local spectral bins |
| `adaptive_window` | integer | `31` | `3..255` | Adaptive sliding window |
| `C` | number | `5.0` | `-255..255` | Adaptive bias |
| `method` | string | `"mean"` | `mean`, `gaussian` | Adaptive statistic |
| `repeats` | integer | `3` | `1..50` | Timing repeats |

### 20.3 Segmentation parameters

| Parameter | Type | Default | Range | Used by | Meaning |
|---|---|---|---|---|---|
| `image_id` | string | required | cached UUID | all | Cached image |
| `algorithm` | string | required | `kmeans`, `mean_shift`, `region_growing`, `agglomerative` | all | Algorithm |
| `feature_mode` | string | `"auto"` | `auto`, `grayscale`, `color` | all | Feature handling |
| `gray_feature_type` | string | `"intensity_position"` | `only_intensity`, `intensity_position` | all | Grayscale features |
| `rgb_feature_type` | string | `"RGB"` | `RGB`, `LAB` | all | Color features |
| `lambda_pos` | number | `0.05` | `0..10` | all | Position feature weight |
| `normalize_intensity` | boolean | `true` | — | all | Scale intensity/RGB to `[0,1]` |
| `n_clusters` | integer | `3` | `1..64` | kmeans, agglomerative | Cluster count |
| `similarity_metric` | string | `"Euclidean"` | `Euclidean`, `Mahalanobis`, `Cosine`, `Manhattan` | kmeans | Distance metric |
| `max_iter` | integer/null | algorithm-dependent | `1..500` | kmeans, mean_shift | Iteration limit |
| `tol` | number/null | algorithm-dependent | `0..10` | kmeans, mean_shift | Convergence tolerance |
| `random_state` | integer/null | `42` | `0..2^31-1` | kmeans | Random seed |
| `h_s` | number | `8.0` | `>0..128` | mean_shift | Spatial bandwidth |
| `h_r` | number | `0.2` | `>0..1000` | mean_shift | Range bandwidth |
| `seed_stride` | integer | `20` | `1..1024` | mean_shift | Seed spacing |
| `merge_radius_s` | number/null | `null` | `0..512` | mean_shift | Spatial merge radius |
| `merge_radius_r` | number/null | `null` | `0..1000` | mean_shift | Range merge radius |
| `threshold` | number/null | `null` | `0..1000` | region_growing | Distance threshold |
| `connectivity` | integer | `8` | `4`, `8` | region_growing | Neighborhood |
| `compare` | string | `"region_mean"` | `region_mean`, `seed`, `neighbor` | region_growing | Reference rule |
| `smooth_sigma` | number | `1.0` | `0..20` | region_growing | Pre-smoothing |
| `min_region_size` | integer | `100` | `0..1,000,000` | region_growing automatic | Small-region merge size |
| `seeds` | array/null | `null` | max 256 | region_growing | Manual `(row, col)` seeds |
| `n_superpixels` | integer | `300` | `8..1000` | agglomerative | SLIC superpixels |
| `compactness` | number | `10.0` | `>0..1000` | agglomerative | SLIC spatial weight |
| `linkage` | string | `"ward"` | `single`, `complete`, `average`, `ward` | agglomerative | Merge linkage |
| `distance_threshold` | number/null | `null` | `0..1,000,000` | agglomerative | Early-stop merge cost |
| `adjacent_only` | boolean | `true` | — | agglomerative | Restrict to touching superpixels |

### 20.4 Frontend defaults

`frontend/src/constants/methods.ts`:

```ts
thresholdDefaults = {
  method: 'optimal', mode: 'both',
  init_mode: 'mean', init_value: 128,
  tol: 0.5, max_iter: 50,
  bins: 256, local_bins: 64,
  n_classes: 3, output: 'levels',
  cmap: 'gray', adaptive_method: 'mean',
  window: 64, overlap: 0.5, min_std: 8,
  C: 0, sigma: 0, pad_mode: 'edge',
}
```

`comparisonDefaults`:

```ts
{ n_classes: 3, window: 64, overlap: 0.5, min_std: 8,
  local_bins: 64, adaptive_window: 31, C: 5,
  method: 'mean', repeats: 3 }
```

`SegmentationLab` starts with:

```ts
algorithm: 'kmeans',
feature_mode: 'auto',
gray_feature_type: 'intensity_position',
rgb_feature_type: 'RGB',
lambda_pos: 0.05,
normalize_intensity: true,
n_clusters: 3,
similarity_metric: 'Euclidean',
max_iter: 100,
tol: 0.0001,
random_state: 42,
h_s: 8,
h_r: 0.2,
seed_stride: 20,
threshold: null,
connectivity: 8,
compare: 'region_mean',
smooth_sigma: 1,
min_region_size: 100,
n_superpixels: 300,
compactness: 10,
linkage: 'ward',
adjacent_only: true,
```

The UI adjusts some defaults when switching algorithms:

- K-Means: `max_iter=100`, `tol=1e-4`, `n_clusters=3`.
- Mean Shift: `max_iter=10`, `tol=1e-3`.
- Agglomerative: `n_clusters=6`.
- Switching color space updates `h_r` and the Region Growing threshold.
- Selecting custom Mean Shift merge radii initializes them to half the bandwidths.

---

## 21. Complexity notes

Let `N = H × W`, `D` = feature dimensions, `K` = classes/clusters, `T` = number of tiles, `S` = number of seeds/superpixels.

| Algorithm | Approximate cost |
|---|---|
| Global Otsu | `O(N + bins)` |
| Local Otsu | `O(N + T·bins)` |
| Global Optimal | `O(max_iter·(N + bins))` |
| Local Optimal | `O(N + T·max_iter·bins)` |
| Global Spectral | `O(K·bins²)` |
| Local Spectral | `O(N + T·K·bins²)` |
| Adaptive mean | `O(N)` |
| Adaptive Gaussian | `O(N·window)` |
| K-Means | `O(N·K·D·iter)` |
| Mean Shift | `O(S·iter·patch_area + N·M)` where `M` = modes |
| Region Growing | `O(N·neighbors + merge_cost)` |
| SLIC | `O(N·iter)` approximately |
| Agglomerative merge | `O(S²·linkage_update)` |

Memory safeguards:

- K-Means chunks distance computation.
- Mean Shift caps seeds and estimated work.
- Spectral DP chunks tiles by `bins²`.
- Region Growing/Agglomerative downscale to 384 px.
- Image cache is capped at 64 entries.

---

## 22. Tests

`backend/segmentation/tests/test_segmentation.py` contains 11 regression tests:

1. `test_feature_extraction_supports_gray_and_color_modes`
2. `test_kmeans_supports_each_notebook_distance_metric`
3. `test_mean_shift_does_not_mutate_features_and_bounds_seed_grid`
4. `test_mean_shift_orders_modes_and_keeps_reconstruction_aligned`
5. `test_label_map_boundary_overlay_marks_region_edges`
6. `test_image_decoder_can_return_gray_and_original_rgb`
7. `test_region_growing_matches_known_grid_and_ramp_results`
8. `test_agglomerative_merge_matches_known_chain_costs`
9. `test_new_algorithms_round_trip_on_gray_and_color`
10. `test_large_new_algorithm_image_is_downscaled_and_restored`
11. `test_api_route_serializes_both_segmentation_outputs`

These cover:

- feature modes,
- all K-Means metrics,
- Mean Shift bounds/order/reconstruction,
- boundary overlay,
- decoder behavior,
- Region Growing correctness on known inputs,
- Agglomerative merge costs,
- grayscale/color round trips,
- downscale/restore behavior,
- API serialization.

Run them from the repository root:

```powershell
.\venv\Scripts\python.exe -m unittest backend.segmentation.tests.test_segmentation -v
```

---

## 23. Known caveats and design notes

### 23.1 OpenCV outside comparison

As noted in section 19, `cv2.resize` and `cv2.cvtColor` are used for preprocessing/feature conversion. The algorithm bodies are from scratch.

### 23.2 In-memory cache

The image cache is per-process. A backend restart invalidates all `image_id` values. The frontend has a one-time recovery path for 404s during thresholding.

### 23.3 Base64 payload size

Every image is sent as base64 inside JSON. This is simple but increases payload size by roughly 33% compared with raw bytes. For large images and comparison grids, responses can be large.

### 23.4 Downscaling

Region Growing and Agglomerative run on at most 384 pixels on the longer side. The label map and reconstruction are restored to original size with nearest-neighbor. This keeps automatic Region Growing and SLIC tractable.

### 23.5 Mean Shift limits

Mean Shift rejects images above 2,000,000 pixels and caps the seed grid at 4,096. It also rejects configurations whose estimated work exceeds 3,600,000,000 operations.

### 23.6 History is session-only

`useSessionHistory` stores entries in React state. Refreshing the page clears them. Pinned entries are not persisted to disk.

### 23.7 Comparison is not a pixel-perfect equality test

Library implementations differ in rounding, threshold equality, histogram range, and border handling. The comparison page reports agreement and IoU rather than asserting exact equality.

### 23.8 `global` is a keyword

The response model uses `global_result` internally and aliases it to `"global"` in JSON.

### 23.9 Parameter filtering

`threshold_image` uses `inspect.signature` to ignore parameters not accepted by the selected algorithm. This lets the frontend send a flat superset of parameters.

### 23.10 Adaptive Gaussian special case

Because `threshold_image` already has a parameter named `method`, the router calls the adaptive core directly when `adaptive_method != "mean"`.

### 23.11 Sample image source

The sample is grayscale, so segmentation on the sample uses grayscale features. Uploaded images retain an RGB source and can use color features.

### 23.12 Frontend auto-run

The thresholding lab auto-runs on parameter changes with a debounce. This is convenient but means a slider drag can produce multiple requests if the user pauses; `AbortController` prevents stale results from winning.

---

## 24. Appendix: file map and run commands

### 24.1 Backend file map

| File | Responsibility |
|---|---|
| `backend/main.py` | FastAPI app, CORS, router mounting, `/health` |
| `backend/thresholding/common.py` | Grayscale conversion, histograms, tiling, interpolation, Gaussian kernel |
| `backend/thresholding/optimal.py` | Intermeans global/local |
| `backend/thresholding/otsu.py` | Otsu global/local |
| `backend/thresholding/spectral.py` | Multi-level Otsu global/local |
| `backend/thresholding/adaptive.py` | Adaptive mean/Gaussian global/local |
| `backend/thresholding/dispatcher.py` | Method/mode dispatch with signature filtering |
| `backend/thresholding/image_utils.py` | Decode/encode, colormaps, histogram/CDF, JSON safety |
| `backend/thresholding/samples.py` | Procedural Nocturne and Koi Garden sample generators |
| `backend/thresholding/comparison.py` | OpenCV/skimage benchmark engine |
| `backend/thresholding/router.py` | Thresholding endpoints, image cache, response models |
| `backend/thresholding/thresholding_core.py` | Backward-compatible re-exports |
| `backend/segmentation/common.py` | Feature extraction, reconstruction, smoothing, label helpers |
| `backend/segmentation/kmeans.py` | K-Means |
| `backend/segmentation/mean_shift.py` | Mean Shift |
| `backend/segmentation/region_growing.py` | Region Growing |
| `backend/segmentation/agglomerative.py` | SLIC + Agglomerative |
| `backend/segmentation/dispatcher.py` | Feature extraction + algorithm dispatch + downscale/restore |
| `backend/segmentation/router.py` | Segmentation endpoint and response model |
| `backend/segmentation/tests/test_segmentation.py` | Regression tests |

### 24.2 Frontend file map

| File | Responsibility |
|---|---|
| `frontend/src/main.tsx` | React entry point |
| `frontend/src/App.tsx` | App state, views, requests, history, layout |
| `frontend/src/services/api.ts` | Typed fetch wrapper |
| `frontend/src/types/api.ts` | API TypeScript types |
| `frontend/src/types/history.ts` | History types |
| `frontend/src/hooks/useSessionHistory.ts` | In-memory history |
| `frontend/src/constants/methods.ts` | Method metadata, defaults, tooltips |
| `frontend/src/components/thresholding/ThresholdingLab.tsx` | Thresholding workspace |
| `frontend/src/components/thresholding/ParameterSidebar.tsx` | Parameter controls |
| `frontend/src/components/thresholding/SplitCompareView.tsx` | Split comparison |
| `frontend/src/components/thresholding/LocalDiagnosticPanel.tsx` | Local diagnostics |
| `frontend/src/components/comparison/MasterComparison.tsx` | Comparison page |
| `frontend/src/components/segmentation/SegmentationLab.tsx` | Segmentation workspace |
| `frontend/src/components/layout/*` | Header, upload modal, history drawer, splash, status banner |

### 24.3 Run commands

Backend:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Build:

```powershell
cd frontend
npm run build
```

Tests:

```powershell
.\venv\Scripts\python.exe -m unittest backend.segmentation.tests.test_segmentation -v
```

### 24.4 API documentation

With the backend running:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
- Health: `http://127.0.0.1:8000/health`

---

## Final summary

- SegCraft’s core algorithms are NumPy implementations ported from the notebooks.
- The notebook helpers are used, not abandoned; the backend reimplements them and adds validation, memory bounds, and API serialization.
- OpenCV is used for benchmarking and for non-algorithmic resize/LAB conversion.
- FastAPI routers group the thresholding and segmentation endpoints; Pydantic models define the contracts.
- The React frontend is a typed client with debounced runs, cancellation, base64 image rendering, and session history.
- The complete parameter surface is documented above, including defaults, ranges, and algorithm-specific meaning.
