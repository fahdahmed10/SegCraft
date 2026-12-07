export type Method = 'optimal' | 'otsu' | 'spectral' | 'adaptive'
export type RunMode = 'global' | 'local' | 'both'
export type SampleKind = 'thresholding' | 'segmentation'
export interface ImageAsset { image_id: string; filename: string; width: number; height: number; image_base64: string; histogram: number[]; source_base64?: string | null }
export interface GlobalRunResult { output_base64: string; ms: number | null; meta: Record<string, unknown>; diagnostics: Record<string, unknown> }
export interface RowProfile { row: number; intensity: number[]; threshold_curves: (number | null)[][] }
export interface LocalRunResult { output_base64: string; ms: number | null; meta: Record<string, unknown>; threshold_min: number | null; threshold_max: number | null; heatmap_base64: string | null; row_profile: RowProfile | null }
export interface ThresholdRunResponse { image_id: string; method: Method; mode: RunMode; global: GlobalRunResult | null; local: LocalRunResult | null }
export interface ThresholdParams {
  image_id: string; method: Method; mode: RunMode; init_mode: 'mean' | 'median' | 'midpoint' | 'manual'; init_value: number; tol: number; max_iter: number; bins: number; local_bins: number; n_classes: number; output: 'levels' | 'means'; cmap: 'gray' | 'viridis' | 'nipy_spectral' | 'turbo'; adaptive_method: 'mean' | 'gaussian'; window: number; overlap: number; min_std: number; C: number; sigma: number; pad_mode: 'edge' | 'reflect'
}
export type SegmentationAlgorithm = 'kmeans' | 'mean_shift' | 'region_growing' | 'agglomerative'
export interface SegmentationParams {
  image_id: string
  algorithm: SegmentationAlgorithm
  feature_mode: 'auto' | 'grayscale' | 'color'
  gray_feature_type: 'only_intensity' | 'intensity_position'
  rgb_feature_type: 'RGB' | 'LAB'
  lambda_pos: number
  normalize_intensity: boolean
  n_clusters: number
  similarity_metric: 'Euclidean' | 'Mahalanobis' | 'Cosine' | 'Manhattan'
  max_iter: number
  tol: number
  random_state: number | null
  h_s: number
  h_r: number
  seed_stride: number
  merge_radius_s: number | null
  merge_radius_r: number | null
  threshold: number | null
  connectivity: 4 | 8
  compare: 'region_mean' | 'seed' | 'neighbor'
  smooth_sigma: number
  min_region_size: number
  seeds: [number, number][]
  n_superpixels: number
  compactness: number
  linkage: 'single' | 'complete' | 'average' | 'ward'
  distance_threshold: number | null
  adjacent_only: boolean
}
export interface SegmentationResponse {
  image_id: string
  algorithm: SegmentationAlgorithm
  width: number
  height: number
  label_map_base64: string
  reconstructed_base64: string
  cluster_count: number
  n_regions: number
  ms: number
  meta: Record<string, unknown>
}
export interface CompareParams { image_id: string; n_classes: number; window: number; overlap: number; min_std: number; local_bins: number; adaptive_window: number; C: number; method: 'mean' | 'gaussian'; repeats: number }
export interface GlobalVsLocalItem { family: string; global_base64: string; local_base64: string; diff_base64: string; global_thresholds: string; local_thresholds: string; global_ms: number | null; local_ms: number | null; ratio: number | null; diff_percent: number | null }
export interface CustomVsLibraryRow { family: string; mode: string; tag: string; name: string; custom_base64: string; library_base64: string; disagreement_base64: string; thr_c: string; thr_l: string; ms_c: number | null; ms_l: number | null; ratio: number | null; agree: number | null; miou: number | null; lib: string; note: string }
export interface GlobalVsLocalTableRow { method: string; global_ms: number | null; local_ms: number | null; ratio: number | null; diff_percent: number | null }
export interface LibraryComparisonTableRow { method: string; mode: string; lib: string; thr_c: string; thr_l: string; ms_c: number | null; ms_l: number | null; ratio: number | null; agree: number | null; miou: number | null; note: string }
export interface CompareResponse { image_id: string; global_vs_local: GlobalVsLocalItem[]; custom_vs_library: CustomVsLibraryRow[]; charts: { tags: string[]; custom_ms: (number | null)[]; library_ms: (number | null)[]; agree: (number | null)[]; miou: (number | null)[] }; summary_tables: { global_vs_local_table: GlobalVsLocalTableRow[]; library_comparison_table: LibraryComparisonTableRow[] } }
