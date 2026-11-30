import type { CompareParams, Method, ThresholdParams } from '../types/api'

export const methodInfo: Record<Method, { title: string; subtitle: string; description: string }> = {
  optimal: { title: 'Optimal', subtitle: 'Iterative intermeans', description: 'Refines a starting threshold until foreground and background means stabilize.' },
  otsu: { title: 'Otsu', subtitle: 'Between-class variance', description: 'Finds the intensity split that best separates two pixel populations.' },
  spectral: { title: 'Spectral', subtitle: 'Multi-level Otsu', description: 'Splits the intensity range into multiple classes using dynamic programming.' },
  adaptive: { title: 'Adaptive', subtitle: 'Local statistic', description: 'Compares pixels against a neighborhood mean or Gaussian-weighted statistic.' },
}
export const thresholdDefaults: Omit<ThresholdParams, 'image_id'> = {
  method: 'optimal', mode: 'both', init_mode: 'mean', init_value: 128, tol: 0.5, max_iter: 50, bins: 256, local_bins: 64, n_classes: 3, output: 'levels', cmap: 'gray', adaptive_method: 'mean', window: 64, overlap: 0.5, min_std: 8, C: 0, sigma: 0, pad_mode: 'edge',
}
export const comparisonDefaults: Omit<CompareParams, 'image_id'> = { n_classes: 3, window: 64, overlap: 0.5, min_std: 8, local_bins: 64, adaptive_window: 31, C: 5, method: 'mean', repeats: 3 }
export const tooltips: Record<string, string> = {
  tol: 'Stops intermeans iteration when the threshold changes by less than this amount.',
  overlap: 'Fraction of each tile shared with its neighbors. Higher overlap smooths tile boundaries.',
  min_std: 'Tiles with lower intensity contrast use the global threshold as a stable fallback.',
  C: 'Bias subtracted from the local statistic. Positive values make foreground selection more selective.',
  sigma: 'Gaussian neighborhood spread. Zero lets the backend choose automatically.',
  pad_mode: 'How image edges are extended when the neighborhood reaches beyond the image.',
  n_classes: 'More classes can increase computation sharply for multi-Otsu.',
}
