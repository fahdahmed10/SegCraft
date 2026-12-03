import { RotateCcw, Zap } from 'lucide-react'
import { comparisonDefaults, tooltips } from '../../constants/methods'
import type { CompareParams } from '../../types/api'
function NumberField({ label, value, min, max, step, set, tip, odd }: { label: string; value: number; min:number;max:number;step:number;set:(n:number)=>void;tip?:string;odd?:boolean }) { return <label className="compare-field"><span title={tip}>{label}{tip && <i className="info-tip">i</i>}</span><input aria-label={label} type="number" min={min} max={max} step={step} value={value} onChange={e=>{const n=Number(e.target.value);if(Number.isFinite(n)){let next=min+Math.round((n-min)/step)*step;next=Math.min(max,Math.max(min,next));if(odd&&next%2===0)next=next+step<=max?next+step:next-step;set(next)}}}/></label> }
export function ComparisonControls({ imageId, onRun, running, params, onParamsChange }: { imageId:string; onRun:(params:CompareParams)=>void; running:boolean; params:Omit<CompareParams,'image_id'>; onParamsChange:(params:Omit<CompareParams,'image_id'>)=>void }) {
  const set = <K extends keyof typeof params>(key:K) => (v:(typeof params)[K]) => onParamsChange({...params,[key]:v})
  const reset = () => onParamsChange(comparisonDefaults)
  return <section className="panel comparison-controls">
    <div className="panel-heading"><div><span className="eyebrow">BENCHMARK CONFIGURATION</span><h2>Comparison parameters</h2></div><button className="text-button" onClick={reset}><RotateCcw size={13}/> Reset</button></div>
    <div className="compare-groups">
      <div className="compare-group"><h3>Classes &amp; intensity</h3><div className="compare-fields">
        <NumberField label="Spectral classes" value={params.n_classes} min={2} max={4} step={1} set={set('n_classes')} tip={tooltips.n_classes}/>
        <NumberField label="Spectral local bins" value={params.local_bins} min={16} max={128} step={16} set={set('local_bins')}/>
        <NumberField label="Minimum std" value={params.min_std} min={0} max={40} step={.5} set={set('min_std')} tip={tooltips.min_std}/>
      </div></div>
      <div className="compare-group"><h3>Local tiles</h3><div className="compare-fields">
        <NumberField label="Tile window px" value={params.window} min={16} max={256} step={8} set={set('window')}/>
        <NumberField label="Overlap" value={params.overlap} min={0} max={.875} step={.125} set={set('overlap')} tip={tooltips.overlap}/>
        <NumberField label="Adaptive window" value={params.adaptive_window} min={3} max={101} step={2} set={set('adaptive_window')} odd/>
        <NumberField label="Adaptive C" value={params.C} min={-30} max={30} step={.5} set={set('C')} tip={tooltips.C}/>
        <label className="compare-field"><span>Adaptive weighting</span><select value={params.method} onChange={e=>set('method')(e.target.value as 'mean'|'gaussian')}><option value="mean">Mean</option><option value="gaussian">Gaussian</option></select></label>
      </div></div>
      <div className="compare-group"><h3>Runtime</h3><div className="compare-fields">
        <NumberField label="Timing repeats" value={params.repeats} min={1} max={20} step={1} set={set('repeats')}/>
      </div><p className="seg-control-hint">Repeats control timing stability for both custom and library implementations.</p></div>
    </div>
    <div className="compare-run-row"><span className="run-note"><Zap size={14}/> Benchmarks all methods and available library equivalents.</span><button className="primary-button" disabled={running||!imageId} onClick={()=>onRun({...params,image_id:imageId})}>{running?<><i className="spinner"/> Running comparison…</>:'Run Full Comparison'}</button></div>
  </section>
}
