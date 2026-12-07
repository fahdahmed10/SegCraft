<p align="center">
  <img src="frontend/public/favicon.png" width="76" height="76" alt="SegCraft logo">
</p>

<h1 align="center">SegCraft</h1>

<p align="center">
  <strong>A classical computer-vision studio for thresholding, segmentation, and side-by-side benchmarking.</strong>
</p>

<p align="center">
  <img alt="React 18" src="https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=white">
  <img alt="TypeScript 5.6" src="https://img.shields.io/badge/TypeScript-5.6-3178C6?style=flat-square&logo=typescript&logoColor=white">
  <img alt="Vite 5" src="https://img.shields.io/badge/Vite-5-646CFF?style=flat-square&logo=vite&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
</p>

<p align="center">
  <img src="screenshots/01-splash.png" alt="SegCraft launch screen with particle logo and SegCraft wordmark" width="100%">
</p>

SegCraft is a full-stack image-processing workspace built around **custom NumPy implementations** of classical thresholding and unsupervised segmentation algorithms. It combines an interactive React interface with a FastAPI backend, a benchmark engine that compares custom methods against OpenCV and scikit-image references, and a visual language built on deep midnight, wine, crimson, and ember tones.

The project is designed for exploration: change parameters, compare global and local behavior, inspect diagnostics, run several segmentation algorithms side by side, and keep snapshots of interesting results in session history.

## Highlights

- **Four thresholding families** — iterative intermeans, Otsu, multi-level Otsu, and adaptive local statistics — each available in global, local, or both modes.
- **Master Comparison** — benchmark custom implementations against OpenCV and scikit-image references with agreement, mIoU, timing, charts, and exportable tables.
- **Four segmentation algorithms** — K-Means, Mean Shift, Region Growing, and Agglomerative segmentation with SLIC superpixels.
- **Multi-slot segmentation workspace** — keep several parameter sets and results open at once, with label-map, reconstruction, and split-compare views.
- **Manual Region Growing seeds** — click directly on the source image to place seeds, or let the backend choose them automatically.
- **Curated synthetic samples** — load **Nocturne**, a grayscale study for thresholding, or **Koi Garden**, a color study for segmentation; images are cached in memory for fast parameter iteration.
- **Session history** — restore thresholding and comparison snapshots, pin favorites, filter entries, and clear unpinned work.
- **Light-first UI with a dark theme** — a deliberate palette, responsive layouts, and a launch intro with a skip control and reduced-motion fallback.
- **From-scratch core** — OpenCV and scikit-image are used for reference benchmarks and image preprocessing, not as replacements for the core algorithms.

## Table of contents

- [Feature tour](#feature-tour)
  - [1. Thresholding Lab](#1-thresholding-lab)
  - [2. Master Comparison](#2-master-comparison)
  - [3. Segmentation Studio](#3-segmentation-studio)
  - [4. Image input](#4-image-input)
  - [5. Session history](#5-session-history)
  - [6. Theme and launch experience](#6-theme-and-launch-experience)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [API overview](#api-overview)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Design language](#design-language)
- [Documentation](#documentation)
- [Notes and limitations](#notes-and-limitations)
- [Acknowledgements](#acknowledgements)

## Feature tour

All screenshots below were captured from the running application using the curated **Nocturne** and **Koi Garden** synthetic samples.

### 1. Thresholding Lab

<p align="center">
  <img src="screenshots/02-thresholding.png" alt="Thresholding Lab showing global and local thresholding results, diagnostics, and histogram" width="100%">
</p>

The Thresholding Lab is the main workspace for global and local binarization. It supports a single image with live parameter changes, automatic re-runs, side-by-side output cards, threshold diagnostics, and a histogram with threshold overlays.

| Method | Core idea | Key controls |
| --- | --- | --- |
| **Optimal** | Iterative intermeans: refine a threshold until foreground and background means stabilize. | `init_mode`, `init_value`, `tol`, `max_iter` |
| **Otsu** | Maximize between-class variance over the histogram. | `bins` |
| **Spectral** | Multi-level Otsu with dynamic programming over histogram bins. | `n_classes`, `bins`, `local_bins`, `output`, `cmap` |
| **Adaptive** | Local mean or Gaussian-weighted threshold with a constant offset. | `adaptive_method`, `window`, `C`, `sigma`, `pad_mode` |

What the workspace gives you:

- **Global, local, and both modes** in one request.
- **Tiled local thresholding** with configurable window size, overlap, and low-contrast fallback.
- **Local diagnostics** including threshold range, threshold-field heatmap, and row profiles for spectral local mode.
- **Global diagnostics** including convergence history, iteration count, and threshold metadata.
- **Histogram and KPI ribbon** for reading intensity distribution and threshold placement at a glance.
- **Output inspection** with fullscreen lightbox, image download, and snapshot saving.

### 2. Master Comparison

<p align="center">
  <img src="screenshots/03-comparison-global-local.png" alt="Master Comparison showing global versus local benchmark results" width="100%">
</p>

Master Comparison runs the custom methods and the available reference implementations in one pass, then presents the results as a benchmark rather than a single output. It is the place to answer questions such as: “How close is my Otsu implementation to OpenCV’s?” and “How much slower is the local version?”

<p align="center">
  <img src="screenshots/04-comparison-libraries.png" alt="Custom versus built-in library comparison with paired outputs" width="100%">
</p>

The comparison workspace includes:

- **Global vs. Local** — compare the custom global and local variants side by side.
- **Custom vs. Libraries** — pair custom NumPy output with OpenCV or scikit-image reference output.
- **Performance & Accuracy** — agreement, mean IoU, timing, and repeat-based stability measurements.
- **Summary Tables** — compact tables for scanning every method and mode.
- **Export Results** — download the benchmark summary as CSV.
- **Configurable benchmark controls** — spectral classes, histogram bins, tile window, overlap, adaptive window, adaptive constant, and timing repeats.

Reference implementations are used only for benchmarking. The core thresholding and segmentation logic remains the project’s own NumPy code.

### 3. Segmentation Studio

The Segmentation workspace exposes four unsupervised algorithms with a shared feature-extraction pipeline and a flexible output area.

<p align="center">
  <img src="screenshots/05-segmentation-kmeans.png" width="49%" alt="K-Means segmentation output">
  <img src="screenshots/06-segmentation-mean-shift.png" width="49%" alt="Mean Shift segmentation output">
</p>
<p align="center">
  <img src="screenshots/07-segmentation-region-growing.png" width="49%" alt="Region Growing segmentation output">
  <img src="screenshots/08-segmentation-agglomerative.png" width="49%" alt="Agglomerative segmentation output">
</p>

| Algorithm | What it does | Main controls |
| --- | --- | --- |
| **K-Means** | Partitions the feature space into compact clusters around centroids. | `n_clusters`, `similarity_metric`, `max_iter`, `tol`, `random_state` |
| **Mean Shift** | Finds density modes with spatial and appearance bandwidths, then merges nearby modes. | `h_s`, `h_r`, `seed_stride`, `merge_radius_s`, `merge_radius_r`, `max_iter`, `tol` |
| **Region Growing** | Grows connected regions from seeds using a similarity threshold and neighborhood rule. | `threshold`, `connectivity`, `compare`, `smooth_sigma`, `min_region_size`, `seeds` |
| **Agglomerative** | Builds SLIC superpixels from scratch, then merges them with a linkage rule. | `n_superpixels`, `compactness`, `n_clusters`, `linkage`, `distance_threshold`, `adjacent_only` |

Shared capabilities:

- **Feature modes** — auto-detect grayscale/color, force grayscale, or force color.
- **Grayscale features** — intensity only, or intensity plus normalized position with a `lambda_pos` weight.
- **Color features** — RGB or LAB, with optional intensity normalization.
- **Output slots** — keep multiple parameter sets and results open; each slot tracks its own dirty state.
- **Three views** — label map with boundary overlay, reconstructed image, and split compare.
- **Manual seed workflow** — click the source image to add Region Growing seeds, undo the last seed, or clear all.
- **Large-image safety** — expensive algorithms can run on a downscaled working copy and are restored to the original resolution.
- **Mean Shift guardrail** — requests above 2,000,000 pixels are rejected with a clear message.

### 4. Image input

<p align="center">
  <img src="screenshots/09-upload-modal.png" alt="Image upload modal with drag-and-drop area" width="100%">
</p>
<p align="center">
  <img src="screenshots/12-sample-menu.png" alt="Sample menu with Nocturne and Koi Garden studies" width="100%">
</p>

- Upload PNG, JPG/JPEG, BMP, TIF/TIFF, or WebP files up to 20 MB.
- Open the **Sample** menu at any time to load one of two procedural studies:
  - **Nocturne** — a grayscale nocturne with a moon, layered mountains, water reflections, a lantern boat, and fine reeds. The wide intensity range and thin details stress both global and local thresholding.
  - **Koi Garden** — a color study with koi, lily pads, ripples, and water-lily flowers. Its overlapping teal, green, orange, cream, and pink regions give clustering and region-growing algorithms distinct segments to discover.
- Uploaded images and Koi Garden retain an oriented RGB source for segmentation; thresholding uses the 8-bit grayscale version.
- Images are cached in memory under a UUID, so changing parameters does not require re-uploading the file. The cache is an in-memory LRU capped at 64 images.

### 5. Session history

<p align="center">
  <img src="screenshots/10-history-drawer.png" alt="Session history drawer with thresholding and comparison entries" width="100%">
</p>

- Thresholding and comparison runs can be saved as snapshots.
- Entries can be pinned, restored, deleted, filtered by Lab, Benchmarks, or Pinned, and cleared in bulk.
- History keeps up to **25 pinned** entries and **15 unpinned** entries.
- Restoring an entry brings back its parameters, image reference, and result view.
- History is session-local and resets when the page session ends.

### 6. Theme and launch experience

<p align="center">
  <img src="screenshots/11-dark-theme.png" alt="Thresholding Lab in dark theme" width="100%">
</p>

- **Light-first interface** with a one-click dark-theme toggle.
- **Responsive layouts** for desktop and narrow screens, including collapsible controls.
- **Launch intro** on full page visits: particles gather into the logo mark, the mark settles, the lockup slides left, and the “SegCraft” wordmark writes in beside it.
- **Skip intro** is always available, and the animation falls back to a static lockup when `prefers-reduced-motion: reduce` is set.

## Tech stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 18, TypeScript 5.6, Vite 5, Tailwind CSS 3.4, Recharts 2.15, Lucide React |
| **Backend** | FastAPI, Uvicorn, Pydantic, python-multipart |
| **Numerical core** | NumPy, SciPy |
| **Imaging** | Pillow, OpenCV (`opencv-python-headless`), scikit-image |
| **Reporting utilities** | pandas, matplotlib |
| **Testing and tooling** | Python `unittest`, TypeScript compiler, Vite production build, headless Edge screenshots |

### From-scratch implementation notes

- Thresholding algorithms, feature extraction, K-Means, Mean Shift, Region Growing, SLIC superpixels, and agglomerative merging are implemented with NumPy.
- OpenCV appears in `backend/thresholding/comparison.py` as a **reference benchmark**, and for `cv2.resize` / `cv2.cvtColor` preprocessing in the segmentation pipeline.
- scikit-image appears as a **reference benchmark** for isodata, multi-Otsu, and local thresholding comparisons.
- Mean Shift uses `scipy.spatial.cKDTree` only to assign pixels to the nearest discovered mode; no scikit-learn clustering is used.
- The backend ports the notebook logic rather than importing notebook symbols directly.

## Architecture

```mermaid
flowchart LR
    UI[React + TypeScript UI] -->|JSON / multipart| API[FastAPI]
    API --> HEALTH[GET /health]
    API --> THRESH[Thresholding router]
    API --> SEG[Segmentation router]
    THRESH --> CACHE[In-memory LRU image cache]
    SEG --> CACHE
    CACHE --> ALGO[NumPy algorithms]
    ALGO --> RESULT[Base64 PNG + JSON metadata]
    RESULT --> UI
```

The frontend keeps image, parameters, results, selected views, toasts, and session history in React state. API calls are typed in `frontend/src/services/api.ts` and proxied through Vite to the FastAPI backend. The backend returns JSON-safe metadata plus raw base64 PNG strings, which the frontend renders with a `data:image/png;base64,...` URL.

## Quick start

### Prerequisites

- Python **3.10+**
- Node.js **18+** and npm
- Git

### 1. Start the backend

From the repository root:

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
# source venv/bin/activate

pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

The API is available at `http://127.0.0.1:8000`, and interactive docs are at `http://127.0.0.1:8000/docs`.

### 2. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`. To point the frontend at a different API origin, create `frontend/.env.local`:

```bash
VITE_API_BASE_URL=http://127.0.0.1:8000
```

### 3. Production build

```bash
cd frontend
npm run build
```

The production bundle is written to `frontend/dist/`.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness probe for the backend connection indicator. |
| `POST` | `/api/thresholding/upload` | Upload an image and cache its grayscale and original RGB representations. |
| `GET` | `/api/thresholding/sample?kind=thresholding` or `?kind=segmentation` | Generate and cache a curated synthetic sample. |
| `POST` | `/api/thresholding/run` | Run global, local, or both thresholding modes for any method. |
| `POST` | `/api/thresholding/compare` | Run the custom-versus-library benchmark suite. |
| `POST` | `/api/segmentation/run` | Run K-Means, Mean Shift, Region Growing, or Agglomerative segmentation. |

Every image field in a JSON response is a raw base64 PNG string without a `data:` prefix. The full request/response contract, parameter bounds, diagnostics, and examples are documented in [`API_CONTRACT.md`](API_CONTRACT.md).

## Project structure

```text
SegCraft/
├── backend/
│   ├── main.py                  # FastAPI app, CORS, router registration, health check
│   ├── thresholding/            # Thresholding router, algorithms, tiling, curated samples, comparison
│   └── segmentation/            # Segmentation router, dispatcher, features, algorithms, tests
├── frontend/
│   ├── public/                  # Favicon and transparent logo mark
│   ├── src/
│   │   ├── components/          # Thresholding, comparison, segmentation, layout
│   │   ├── hooks/               # Session history hook
│   │   ├── services/            # Typed API wrapper
│   │   ├── types/               # API and history types
│   │   ├── App.tsx              # Application state and request orchestration
│   │   └── redesign.css         # Design system, responsive layout, splash styles
│   └── package.json
├── docs/
│   ├── CODE_EXPLAINED.md        # Deep code and algorithm walkthrough
│   └── CODE_EXPLAINED.pdf       # PDF version of the walkthrough
├── screenshots/                 # README feature screenshots
├── API_CONTRACT.md              # Endpoint contract and parameter reference
└── README.md
```

## Testing

Run the backend segmentation regression suite from the repository root:

```bash
.\venv\Scripts\python.exe -m unittest backend.segmentation.tests.test_segmentation -v
```

On macOS or Linux:

```bash
./venv/bin/python -m unittest backend.segmentation.tests.test_segmentation -v
```

The suite covers feature extraction, K-Means distance metrics, Mean Shift seed-grid safety and reconstruction alignment, boundary overlays, Region Growing, Agglomerative merge costs, large-image downscaling, and API serialization. The current suite contains **11 tests**.

Build the frontend to verify TypeScript and the production bundle:

```bash
cd frontend
npm run build
```

## Design language

SegCraft uses a deliberately warm, high-contrast palette that moves from deep midnight through wine and crimson to ember.

| Token | Hex | Role |
| --- | --- | --- |
| Midnight | `#03071E` | Deep background, dark theme, splash |
| Deep maroon | `#370617` | Dark surfaces and depth |
| Wine | `#6A040F` | Secondary accents and gradients |
| Crimson | `#9D0208` | Strong accents and active states |
| Ember | `#DC2F02` | Primary action color and highlights |

The interface is light-first. The dark theme reuses the same palette with different surface contrast, and the splash animation uses the transparent white logo mark with ember particles.

## Documentation

- [`docs/CODE_EXPLAINED.md`](docs/CODE_EXPLAINED.md) — comprehensive code, algorithm, router, endpoint, parameter, and frontend-flow walkthrough.
- [`docs/CODE_EXPLAINED.pdf`](docs/CODE_EXPLAINED.pdf) — PDF version of the same deep dive.
- [`API_CONTRACT.md`](API_CONTRACT.md) — endpoint request/response contract and parameter reference.
- [`frontend/README.md`](frontend/README.md) — frontend-specific run notes.

## Notes and limitations

- Images and session history are **in memory**. Restarting the backend clears the image cache; reloading the frontend clears session history.
- Mean Shift is intentionally capped at **2,000,000 pixels** per request. Very large images are downscaled for expensive algorithms and restored to the original display size.
- Benchmark timings depend on hardware, image size, and parameter choices. Use the timing-repeat control when comparing runs.
- The launch intro plays on full page visits, not on every client-side view switch. It can be skipped and respects reduced-motion preferences.
- The comparison engine uses OpenCV and scikit-image as reference implementations; it is not a claim that those libraries power the core algorithms.

## Acknowledgements

This project was created by:

- **Fahd Ahmed**
- **Bassel Shaheen**
- **Nardeen Ezz**
- **Mohanud Hassan AbdelNaby**

Built with FastAPI, React, NumPy, SciPy, OpenCV, scikit-image, Vite, Tailwind CSS, Recharts, and Lucide. Thanks to the open-source community for the tools and reference implementations that made the comparison work possible.
