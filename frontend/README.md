# SegCraft Frontend

React, Vite, and TypeScript interface for SegCraft thresholding and clustering
segmentation.

The Segmentation workspace exposes K-Means and Mean Shift controls. Uploaded
images remain grayscale for thresholding, while their original color is
available to segmentation.

## Run locally

From the repository root, start the API:

```bash
uvicorn backend.main:app --reload --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`. To use another API origin, set `VITE_API_BASE_URL` in `frontend/.env.local` (for example `VITE_API_BASE_URL=http://127.0.0.1:8000`).

Create a production bundle with `npm run build` from `frontend/`.
