# Segmentation Module

The package provides notebook-derived feature extraction, K-Means clustering,
Mean Shift segmentation, Region Growing, SLIC + Agglomerative merging, a
dispatcher, and the `/api/segmentation/run` route.

Uploaded images are shared with thresholding through its existing image cache.
Thresholding continues to use the cached 8-bit grayscale image, while
segmentation uses the retained oriented RGB source when available. Sample
images remain grayscale.

Mean Shift caps its seed grid at 4,096 seeds, assigns pixels in bounded chunks,
rejects images above 2,000,000 pixels, and bounds the estimated per-request
work at 3,600,000,000 estimated operations to avoid unbounded processing and
intermediate allocations.

Its defaults remain conservative (`max_iter=10`, `seed_stride=20`); requested
seed strides may be increased to respect the seed cap. Mode IDs are ordered by
appearance then position, and rendered label maps outline region boundaries.
Reconstructed mode images remain unchanged.

Region Growing and Agglomerative segmentation drop alpha and downscale the
longer side to at most 384 pixels before processing, then restore the label map
and reconstruction to the cached image dimensions. Region Growing supports
4/8-connectivity, running-mean/seed/neighbour comparison, Gaussian smoothing,
small-region merging in automatic mode, and explicit `(row, col)` seeds.
Agglomerative segmentation builds SLIC superpixels and merges them with
single/complete/average/ward linkage, optional distance stopping, and optional
adjacent-only merging. The cached source image is never overwritten.
