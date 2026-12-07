# SegCraft API Contract

Base URL (local development): `http://localhost:8000`
CORS is enabled for all origins (`allow_origins=["*"]`).

> **Image encoding note:** Every `*_base64` field in JSON responses is a raw base64-encoded PNG string (no `data:` prefix). In HTML/React, render it with:
>
> ```tsx
> <img src={`data:image/png;base64,${payload.output_base64}`} alt="..." />
> ```
>
> Any non-finite floating-point value (`NaN` / `Infinity`) is serialized as JSON `null`.

---

## Running the Backend

From the repository root:

```bash
uvicorn backend.main:app --reload --port 8000
```

Health check:

- `GET /health` -> `{"status": "ok"}`

---

## 1. Image Loading & Caching

Uploaded or sample images are converted to 8-bit grayscale (`HxW uint8`) and cached in memory under a UUID `image_id` (LRU capacity: 64 images), so slider updates do not re-upload the image. Uploaded images and the color sample also retain their oriented 8-bit RGB source for the segmentation API; thresholding continues to use grayscale.

### 1.1 `POST /api/thresholding/upload`

Upload an image file (`multipart/form-data`).

**Request**
- Content-Type: `multipart/form-data`
- Form field `file`: binary image file (PNG, JPEG, BMP, TIFF, WebP, etc.)

**Response (`200 OK`)**
```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "sample.png",
  "width": 640,
  "height": 480,
  "image_base64": "<base64 PNG>",
  "histogram": [0, 0, 12, "... 256 integer counts total ..."],
  "source_base64": "<base64 RGB PNG>"
}
```

**Errors**
- `400 Bad Request`: empty file or unreadable/unsupported image bytes.

---

### 1.2 `GET /api/thresholding/sample`

Generate one of the curated procedural 640x480 samples (`backend/thresholding/samples.py`), cache it, and return the same payload as `/upload`.

**Query parameters**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `kind` | `string` | `"thresholding"` | `"thresholding"` returns **Nocturne**, a grayscale study. `"segmentation"` returns **Koi Garden**, a color study with an additional RGB source. |

**Response (`200 OK`) — `kind=thresholding`**
```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "sample_nocturne.png",
  "width": 640,
  "height": 480,
  "image_base64": "<base64 PNG>",
  "histogram": [0, 0, 0, "... 256 integer counts total ..."]
}
```

`source_base64` is omitted for Nocturne because the grayscale image is the only representation.

**Response (`200 OK`) — `kind=segmentation`**
```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "sample_koi_garden.png",
  "width": 640,
  "height": 480,
  "image_base64": "<base64 grayscale PNG>",
  "histogram": [0, 0, 0, "... 256 integer counts total ..."],
  "source_base64": "<base64 RGB PNG>"
}
```

**Errors**
- `422 Unprocessable Entity`: `kind` is not `thresholding` or `segmentation`.

---

## 2. Thresholding Execution

### `POST /api/thresholding/run`

Run Global, Local, or Both modes for any of the four thresholding methods (`optimal`, `otsu`, `spectral`, `adaptive`) on a cached `image_id`.

#### Request Body (`application/json`)

##### Required Fields

| Field | Type | Allowed Values | Description |
|---|---|---|---|
| `image_id` | `string` | UUID from `/upload` or `/sample` | Cached image identifier |
| `method` | `string` | `"optimal"` \| `"otsu"` \| `"spectral"` \| `"adaptive"` | Thresholding algorithm |
| `mode` | `string` | `"global"` \| `"local"` \| `"both"` (default `"both"`) | Execution mode(s) |

##### Method-Specific & Local Parameters (Widget Defaults & Bounds)

All optional parameters can always be included in a flat JSON object; parameters not used by the active `(method, mode)` pair are safely ignored.

| Parameter | Type | Used By | Widget Default | Widget Min | Widget Max | Widget Step | Notes / Options |
|---|---|---|---|---|---|---|---|
| `init_mode` | `string` | `optimal` (global & local) | `"mean"` | — | — | — | `"mean"` \| `"median"` \| `"midpoint"` \| `"manual"` |
| `init_value` | `number` | `optimal` (global & local) | `128` | `0` | `255` | `1` | Initial threshold `T0` when `init_mode="manual"` |
| `tol` | `number` | `optimal` (global & local) | `0.5` | `0.001` | `10.0` | log `0.05` | Convergence tolerance (`FloatLogSlider`, `10^-3..10^1`) |
| `max_iter` | `integer` | `optimal` (global & local) | `50` | `1` | `100` | `1` | API accepts `1..1000` |
| `bins` | `integer` | `otsu` (global & local), `spectral` (global) | `256` | `2` (`otsu`) / `16` (`spectral`) | `256` | `1` | Histogram quantization bins |
| `local_bins` | `integer` | `spectral` (local) | `64` | `16` | `256` | `16` | Bins per tile for local DP (`O(bins^2)`); API accepts `2..256` |
| `n_classes` | `integer` | `spectral` (global & local) | `3` | `2` | `8` | `1` | Number of classes `k` (`k-1` thresholds) |
| `output` | `string` | `spectral` (global & local) | `"levels"` | — | — | — | `"levels"` (evenly spaced gray) \| `"means"` (class mean intensity) |
| `cmap` | `string` | `spectral` (global & local) | `"gray"` | — | — | — | `"gray"` \| `"viridis"` \| `"nipy_spectral"` \| `"turbo"` |
| `adaptive_method` | `string` | `adaptive` (global & local) | `"mean"` | — | — | — | `"mean"` \| `"gaussian"` |
| `window` | `integer \| null` | `optimal`/`otsu`/`spectral` (local), `adaptive` (local) | `64` (tiled) / `31` (adaptive) | `16` (tiled) / `3` (adaptive) | `256` (tiled) / `121` (adaptive) | `8` (tiled) / `2` (adaptive) | If omitted/`null`, resolves to `31` for `adaptive` and `64` for tiled methods; adaptive forces odd `>= 3` |
| `overlap` | `number` | `optimal`/`otsu`/`spectral` (local) | `0.5` | `0.0` | `0.875` | `0.125` | Tile overlap fraction; quantized to `1 - 1/m` |
| `min_std` | `number` | `optimal`/`otsu`/`spectral` (local) | `8.0` | `0.0` | `40.0` | `0.5` | Tiles below this contrast fall back to global threshold(s) |
| `C` | `number \| null` | `optimal`/`otsu`/`spectral` (local), `adaptive` (global & local) | `0.0` (tiled) / `5.0` (adaptive) | `-30.0` | `30.0` | `0.5` | If omitted/`null`, resolves to `5.0` for `adaptive` and `0.0` for tiled methods |
| `sigma` | `number` | `adaptive` (global & local) | `0.0` | `0.0` | `40.0` | `0.5` | Gaussian `sigma` (`0.0` = automatic) |
| `pad_mode` | `string` | `adaptive` (local) | `"edge"` | — | — | — | `"edge"` \| `"reflect"` |

**Example Request**
```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "method": "spectral",
  "mode": "both",
  "n_classes": 3,
  "bins": 256,
  "local_bins": 64,
  "output": "levels",
  "cmap": "viridis",
  "window": 64,
  "overlap": 0.5,
  "min_std": 8.0,
  "C": 0.0
}
```

#### Response Body (`200 OK`)

```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "method": "spectral",
  "mode": "both",
  "global": {
    "output_base64": "<base64 PNG>",
    "ms": 1.42,
    "meta": { "...": "JSON-safe core metadata (no raw numpy arrays)" },
    "diagnostics": { "...": "method-specific object (see below)" }
  },
  "local": {
    "output_base64": "<base64 PNG>",
    "ms": 14.85,
    "meta": { "...": "JSON-safe core metadata (no raw numpy arrays)" },
    "threshold_min": 58.0,
    "threshold_max": 196.0,
    "heatmap_base64": "<magma-colormapped PNG of threshold_map, or null if constant image>",
    "row_profile": {
      "row": 240,
      "intensity": [41, 44, "... W ints ..."],
      "threshold_curves": [
        [75.1, 75.3, "... W floats for T1(x) ..."],
        [142.0, 142.4, "... W floats for T2(x) ..."]
      ]
    }
  }
}
```

- When `mode` is `"global"`, `"local"` is `null`.
- When `mode` is `"local"`, `"global"` is `null`.
- On `"local"`, `row_profile` is present for `method="spectral"` and `null` for `"optimal"`, `"otsu"`, and `"adaptive"`.

##### `global.meta` & `global.diagnostics` by Method

1. **`method = "optimal"`**
   - `meta`: `{"method": "optimal_iterative", "mode": "global", "threshold": float, "init_value": float, "iterations": int, "converged": bool, "tol": float, "history": float[]}`
   - `diagnostics`:
     ```json
     {
       "history": [91.4, 118.2, 124.0, 124.21]
     }
     ```

2. **`method = "otsu"`**
   - `meta`: `{"method": "otsu", "mode": "global", "threshold": int, "bins": int, "between_class_variance": float, "separability": float}`
   - `diagnostics`:
     ```json
     {
       "candidate_thresholds": [0, 1, 2, "... length = bins ..."],
       "sigma_b": [0.0, 12.4, "... length = bins ..."],
       "separability": 0.642
     }
     ```

3. **`method = "spectral"`**
   - `meta`: `{"method": "spectral", "mode": "global", "thresholds": int[], "n_classes": int, "requested_classes": int, "bins": int, "between_class_variance": float, "separability": float, "class_means": float[]}`
   - `diagnostics`:
     ```json
     {
       "thresholds": [95, 162],
       "separability_curve": [
         {"k": 2, "separability": 0.58},
         {"k": 3, "separability": 0.79},
         {"k": 4, "separability": 0.87},
         {"k": 5, "separability": 0.91},
         {"k": 6, "separability": 0.93},
         {"k": 7, "separability": 0.95},
         {"k": 8, "separability": 0.96}
       ],
       "class_means": [68.2, 126.4, 185.1]
     }
     ```

4. **`method = "adaptive"`**
   - `meta`: `{"method": "adaptive_global_mean" | "adaptive_global_gaussian", "mode": "global", "threshold": float, "statistic": float, "C": float, "sigma": [float, float] | null}`
   - `diagnostics`:
     ```json
     {
       "cdf": [0.0, 0.0, 0.0012, "... 256 floats in [0.0, 1.0] ..."],
       "percent_above": 54.3
     }
     ```

##### `local.meta` by Method

- **Tiled methods (`optimal`, `otsu`, `spectral`)** share:
  `method`, `mode`, `window`, `window_effective`, `stride`, `overlap_effective`, `tiles` (`[gy, gx]`), `n_tiles`, `fallback_tiles`, `min_std`, `C`, `global_fallback`, `threshold_min`, `threshold_mean`, `threshold_max`
  - `optimal`: adds `mean_iterations`
  - `otsu`: adds `bins`
  - `spectral`: adds `n_classes`, `requested_classes`, `bins`, `class_means`, `thresholds`
- **`adaptive` local**:
  `method` (`"adaptive_local_mean"` | `"adaptive_local_gaussian"`), `mode`, `window` (forced odd), `C`, `sigma` (`float | null`), `pad_mode`, `threshold_min`, `threshold_mean`, `threshold_max`

**Errors**
- `404 Not Found`: `image_id` not in cache.
- `422 Unprocessable Entity`: validation error on parameters.

---

## 4. Clustering & Region Segmentation

Segmentation uses the same cached `image_id` from `/api/thresholding/upload` or
`/api/thresholding/sample`. Uploaded RGB pixels are retained separately from the
grayscale thresholding image. Sample images are grayscale.

### `POST /api/segmentation/run`

Run one segmentation algorithm on the cached source image.

#### Request Body (`application/json`)

| Parameter | Type | Default | Description |
|---|---|---|---|
| `image_id` | `string` | required | Cached image identifier |
| `algorithm` | `string` | required | `"kmeans"`, `"mean_shift"`, `"region_growing"`, or `"agglomerative"` |
| `feature_mode` | `string` | `"auto"` | `"auto"` detects grayscale/color; `"grayscale"` or `"color"` forces feature handling |
| `gray_feature_type` | `string` | `"intensity_position"` | `"only_intensity"` or `"intensity_position"` |
| `rgb_feature_type` | `string` | `"RGB"` | `"RGB"` or `"LAB"` |
| `lambda_pos` | `number` | `0.05` | Grayscale position feature weight (`0..10`); Mean Shift uses `h_s` for spatial weighting |
| `normalize_intensity` | `boolean` | `true` | Scale grayscale/RGB intensity features as in the notebook |
| `n_clusters` | `integer` | `3` | K-Means/Agglomerative cluster count (`1..64`) |
| `similarity_metric` | `string` | `"Euclidean"` | K-Means metric: `"Euclidean"`, `"Mahalanobis"`, `"Cosine"`, or `"Manhattan"` |
| `max_iter` | `integer \| null` | `100` for K-Means, `10` for Mean Shift | Iteration limit (`1..500`); Mean Shift applies it per seed |
| `tol` | `number \| null` | `0.0001` for K-Means, `0.001` for Mean Shift | Convergence tolerance (`0..10`) |
| `random_state` | `integer \| null` | `42` | K-Means random initialization seed (`0..2,147,483,647`, or `null` for nondeterministic initialization) |
| `h_s` | `number` | `8.0` | Mean Shift spatial bandwidth (`(0,128]`) |
| `h_r` | `number` | `0.2` | Mean Shift feature/range bandwidth (`(0,1000]`); LAB features generally need a larger value |
| `seed_stride` | `integer` | `20` | Mean Shift seed spacing in pixels (`1..1024`); effective spacing is increased when needed to cap the seed grid at 4,096 |
| `merge_radius_s` | `number \| null` | `null` | Optional spatial mode-merge radius; defaults to `0.5 * h_s` |
| `merge_radius_r` | `number \| null` | `null` | Optional feature mode-merge radius; defaults to `0.5 * h_r` |
| `threshold` | `number \| null` | `null` | Region-growing distance threshold; `null` resolves to `0.08` for grayscale/RGB and `10.0` for LAB |
| `connectivity` | `integer` | `8` | Region-growing neighbourhood: `4` or `8` |
| `compare` | `string` | `"region_mean"` | Region-growing comparison: `"region_mean"`, `"seed"`, or `"neighbor"` |
| `smooth_sigma` | `number` | `1.0` | Region-growing Gaussian smoothing sigma (`0..20`) |
| `min_region_size` | `integer` | `100` | Region-growing automatic-mode small-region merge size |
| `seeds` | `array \| null` | `null` | Region-growing `(row, col)` seeds in original image pixels; `null`/empty runs automatic mode |
| `n_superpixels` | `integer` | `300` | Agglomerative SLIC superpixel count (`8..1000`) |
| `compactness` | `number` | `10.0` | Agglomerative SLIC compactness (`>0`) |
| `linkage` | `string` | `"ward"` | Agglomerative linkage: `"single"`, `"complete"`, `"average"`, or `"ward"` |
| `distance_threshold` | `number \| null` | `null` | Optional agglomerative maximum merge cost; stops early when exceeded |
| `adjacent_only` | `boolean` | `true` | Agglomerative merges only touching superpixels, keeping regions connected |

#### Response Body (`200 OK`)

```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "algorithm": "kmeans",
  "width": 640,
  "height": 480,
  "label_map_base64": "<turbo-colormapped PNG of integer labels with outlined boundaries>",
  "reconstructed_base64": "<base64 PNG of cluster centers, modes, or region means>",
  "cluster_count": 3,
  "n_regions": 3,
  "ms": 24.7,
  "meta": {
    "cluster_count": 3,
    "n_iter": 8,
    "n_clusters_requested": 3,
    "algorithm": "kmeans",
    "feature_mode": "auto"
  }
}
```

`cluster_count` is the number of labels actually present (K-Means clusters,
Mean Shift modes, region-growing regions, or agglomerative clusters);
`n_regions` is the same count under a region-oriented name. `meta` includes
algorithm and feature settings; Mean Shift also reports its seed count,
requested/effective stride, bandwidths, and merge radii. K-Means reports its
metric, iteration count, tolerance, seed, and centroids. Region growing reports
the resolved threshold, connectivity, comparison rule, smoothing, minimum
region size, and seed mode; agglomerative reports superpixel/linkage settings
and merge count. Image fields are raw base64-encoded PNG strings. This endpoint
runs a single algorithm per request; there is no separate cross-algorithm
comparison endpoint.

Region growing and agglomerative segmentation drop any alpha channel and
downscale the longer side to at most 384 pixels before processing, then resize
the label map and reconstruction back to the cached image dimensions. The
`resize_scale`, `processed_width`, and `processed_height` values in `meta`
describe that step, and explicit seeds are scaled into processed coordinates.
The cached original image is never modified, so it can be reprocessed.

Mean Shift mode IDs are compacted after pixel assignment and ordered by
appearance features, then spatial position. Label maps outline region
boundaries; reconstructed images remain the unmodified cluster/mode/region
values.

**Errors**
- `404 Not Found`: `image_id` not in cache.
- `413 Payload Too Large`: Mean Shift image exceeds 2,000,000 pixels.
- `422 Unprocessable Entity`: invalid parameters, unsupported features, or Mean Shift settings that exceed the 3,600,000,000 estimated-work budget (reduce `h_s`/`max_iter` or increase `seed_stride`).

---

## 3. Master Comparison & Library Benchmarking

### `POST /api/thresholding/compare`

Runs `run_comparison(...)` across all four thresholding families (Global and Local) and benchmarks them against OpenCV and scikit-image equivalents.

#### Request Body (`application/json`)

| Parameter | Type | Default | Widget Min | Widget Max | Widget Step | Description |
|---|---|---|---|---|---|---|
| `image_id` | `string` | required | — | — | — | Cached image identifier |
| `n_classes` | `integer` | `3` | `2` | `4` | `1` | Spectral classes (capped at 4 due to `skimage.threshold_multiotsu` complexity) |
| `window` | `integer` | `64` | `16` | `256` | `8` | Tile window size (px) for Optimal / Otsu / Spectral local |
| `overlap` | `number` | `0.5` | `0.0` | `0.875` | `0.125` | Tile overlap fraction |
| `min_std` | `number` | `8.0` | `0.0` | `40.0` | `0.5` | Minimum tile contrast (std) before falling back to global |
| `local_bins` | `integer` | `64` | `16` | `128` | `16` | Histogram bins for local Spectral |
| `adaptive_window` | `integer` | `31` | `3` | `101` | `2` | Sliding window size for local Adaptive |
| `C` | `number` | `5.0` | `-30.0` | `30.0` | `0.5` | Offset `C` for Adaptive (Global & Local) |
| `method` | `string` | `"mean"` | — | — | — | Adaptive weighting: `"mean"` \| `"gaussian"` |
| `repeats` | `integer` | `3` | `1` | `20` | `1` | Timing repeats (best-of-`repeats` ms) |

**Example Request**
```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "n_classes": 3,
  "window": 64,
  "overlap": 0.5,
  "min_std": 8.0,
  "local_bins": 64,
  "adaptive_window": 31,
  "C": 5.0,
  "method": "mean",
  "repeats": 3
}
```

#### Response Body (`200 OK`)

Structured into the four sections of Cell 6B:

```json
{
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "global_vs_local": [
    {
      "family": "Optimal",
      "global_base64": "<base64 PNG>",
      "local_base64": "<base64 PNG>",
      "diff_base64": "<Reds-colormapped disagreement PNG>",
      "global_thresholds": "[124.21]",
      "local_thresholds": "tile T [118.40] (70/80 tiles)",
      "global_ms": 0.35,
      "local_ms": 2.41,
      "ratio": 6.89,
      "diff_percent": 18.42
    }
  ],
  "custom_vs_library": [
    {
      "family": "Optimal",
      "mode": "Global",
      "tag": "Optimal G vs isodata",
      "name": "Optimal · Global",
      "custom_base64": "<base64 PNG>",
      "library_base64": "<base64 PNG>",
      "disagreement_base64": "<Reds-colormapped disagreement PNG>",
      "thr_c": "[124.21]",
      "thr_l": "[124]",
      "ms_c": 0.35,
      "ms_l": 0.88,
      "ratio": 0.40,
      "agree": 99.91,
      "miou": 99.82,
      "lib": "skimage.threshold_isodata",
      "note": "No OpenCV equivalent; ISODATA = same intermeans iteration"
    }
  ],
  "charts": {
    "tags": ["Optimal G vs isodata", "Optimal L vs isodata/tile", "... 11 items ..."],
    "custom_ms": [0.35, 2.41, "..."],
    "library_ms": [0.88, 35.2, "..."],
    "agree": [99.91, 99.45, "..."],
    "miou": [99.82, 98.90, "..."]
  },
  "summary_tables": {
    "global_vs_local_table": [
      {
        "method": "Optimal",
        "global_ms": 0.35,
        "local_ms": 2.41,
        "ratio": 6.89,
        "diff_percent": 18.42
      }
    ],
    "library_comparison_table": [
      {
        "method": "Optimal",
        "mode": "Global",
        "lib": "skimage.threshold_isodata",
        "thr_c": "[124.21]",
        "thr_l": "[124]",
        "ms_c": 0.35,
        "ms_l": 0.88,
        "ratio": 0.40,
        "agree": 99.91,
        "miou": 99.82,
        "note": "No OpenCV equivalent; ISODATA = same intermeans iteration"
      }
    ]
  }
}
```

##### Notes on `custom_vs_library` & `charts` Entries (11 Benchmark Rows)

1. `Optimal G vs isodata` (`skimage.threshold_isodata`)
2. `Optimal L vs isodata/tile` (`skimage.threshold_isodata per tile`)
3. `Otsu G vs OpenCV` (`cv2.threshold(OTSU)`)
4. `Otsu G vs skimage` (`skimage.threshold_otsu`)
5. `Otsu L vs OpenCV/tile` (`cv2.threshold(OTSU) per tile`)
6. `Otsu L vs skimage/tile` (`skimage.threshold_otsu per tile`)
7. `Spectral G vs multiotsu` (`skimage.threshold_multiotsu`)
8. `Spectral L vs multiotsu/tile` (`skimage.threshold_multiotsu per tile`)
9. `Adaptive G vs OpenCV` (`cv2.mean / getGaussianKernel + cv2.threshold`)
10. `Adaptive L vs OpenCV` (`cv2.adaptiveThreshold`)
11. `Adaptive L vs skimage` (`skimage.threshold_local`)

**Errors**
- `404 Not Found`: `image_id` not in cache.
- `422 Unprocessable Entity`: validation error on parameters.
