import type { ThresholdRunResponse } from '../../types/api'
const num = (v: unknown, digits = 1) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—'
const arr = (v: unknown) => Array.isArray(v) ? v.filter(x => typeof x === 'number' && Number.isFinite(x)) as number[] : []
export function KpiRibbon({ result }: { result: ThresholdRunResponse | null }) {
  if (!result) return <div className="kpi-ribbon"><div className="kpi-card"><span>RESULTS</span><b>Ready to compute</b><small>Set parameters and apply</small></div></div>
  const g = result.global; const l = result.local; const gm = g?.meta ?? {}; const lm = l?.meta ?? {}; const thresholds = arr(gm.thresholds); const threshold = gm.threshold
  const globalValue = thresholds.length ? thresholds.map(x => num(x,0)).join(' · ') : num(threshold,1)
  const tile = Array.isArray(lm.tiles) ? `${String(lm.tiles[1] ?? '—')}×${String(lm.tiles[0] ?? '—')} tiles · eff. ${num(lm.window_effective,0)}px · ${num(lm.fallback_tiles,0)} fallback` : result.method === 'adaptive' ? `window ${num(lm.window,0)}px · σ=${lm.sigma == null ? 'auto' : num(lm.sigma)}` : 'Local threshold map'
  let highlight = 'Threshold result'
  if (result.method === 'optimal') highlight = `Iterations: ${num(gm.iterations,0)} · ${gm.converged === true ? 'Converged' : gm.converged === false ? 'Max iter reached' : '—'}`
  if (result.method === 'otsu' || result.method === 'spectral') highlight = `Separability: ${num(gm.separability,3)}`
  if (result.method === 'adaptive') highlight = g ? `% Above T: ${num(g.diagnostics.percent_above,1)}%` : `Mean threshold: ${num(lm.threshold_mean)}`
  return <div className="kpi-ribbon">{g && <div className="kpi-card"><span>GLOBAL THRESHOLD{thresholds.length > 1 ? 'S' : ''}</span><b className="mono">{globalValue}</b><small>Runtime {num(g.ms,2)} ms</small></div>}{l && <div className="kpi-card"><span>LOCAL THRESHOLD RANGE</span><b className="mono">[{num(l.threshold_min)}, {num(l.threshold_max)}]</b><small>Mean {num(lm.threshold_mean)} · {num(l.ms,2)} ms</small></div>}{l && <div className="kpi-card"><span>LOCAL GRID SUMMARY</span><b className="kpi-summary">{tile}</b><small>{result.method === 'spectral' ? 'Multi-threshold profile available' : 'Threshold field diagnostics'}</small></div>}<div className="kpi-card accent-card"><span>{result.method.toUpperCase()} HIGHLIGHT</span><b>{highlight}</b><small>{result.method === 'otsu' ? `Between-class variance ${num(gm.between_class_variance,2)}` : result.method === 'spectral' ? `${num(gm.n_classes,0)} classes requested` : result.method === 'optimal' ? `Tolerance ${num(gm.tol,3)}` : 'Adaptive decision statistic'}</small></div></div>
}
