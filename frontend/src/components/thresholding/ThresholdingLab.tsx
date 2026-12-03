import { useEffect, useRef, useState } from 'react'
import { BookmarkPlus, ChevronDown, ChevronUp } from 'lucide-react'
import type { ImageAsset, ThresholdParams, ThresholdRunResponse } from '../../types/api'
import { GlobalDiagnosticChart } from './GlobalDiagnosticChart'
import { HistogramChart } from './HistogramChart'
import { ImageCard, type ImageComparisonPair, type ImagePanelItem } from './ImageCard'
import { KpiRibbon } from './KpiRibbon'
import { LocalDiagnosticPanel } from './LocalDiagnosticPanel'
import { ParameterSidebar } from './ParameterSidebar'

const methodLabels: Record<ThresholdParams['method'], string> = {
  optimal: 'Iterative intermeans',
  otsu: 'Between-class variance',
  spectral: 'Multi-level Otsu',
  adaptive: 'Local statistic',
}

export function ThresholdingLab({ image, result, running, onRun, params, onParamsChange, restoreToken, canSaveSnapshot, onSaveSnapshot }: { image: ImageAsset | null; result: ThresholdRunResponse | null; running: boolean; onRun: (params: ThresholdParams) => void; params: ThresholdParams; onParamsChange: (params: ThresholdParams) => void; restoreToken: number; canSaveSnapshot: boolean; onSaveSnapshot: () => void }) {
  const [autoRun, setAutoRun] = useState(true)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const restoreSignatureRef = useRef<string | null>(restoreToken > 0 ? JSON.stringify(params) : null)
  const appliedRestoreTokenRef = useRef(restoreToken)
  const updateParams = (next: ThresholdParams) => { onParamsChange({ ...next, image_id: image?.image_id ?? '' }) }
  useEffect(() => {
    if (appliedRestoreTokenRef.current === restoreToken) return
    appliedRestoreTokenRef.current = restoreToken
    restoreSignatureRef.current = JSON.stringify(params)
  }, [restoreToken, params])
  useEffect(() => { if (image && params.image_id !== image.image_id) onParamsChange({ ...params, image_id: image.image_id }) }, [image?.image_id])
  useEffect(() => {
    const signature = JSON.stringify(params)
    if (restoreSignatureRef.current === signature) { restoreSignatureRef.current = null; return }
    restoreSignatureRef.current = null
    if (!autoRun || !image || params.image_id !== image.image_id) return
    const delay = params.method === 'spectral' && params.mode !== 'global' ? 350 : 250
    const timer = window.setTimeout(() => onRun(params), delay)
    return () => window.clearTimeout(timer)
  }, [params, autoRun, image?.image_id, onRun, restoreToken])
  const stem = image?.filename.replace(/\.[^.]+$/,'').toLowerCase().replace(/[^a-z0-9]+/g,'_') ?? 'image'
  const items: ImagePanelItem[] = image ? [
    {title:'Original · Grayscale',base64:image.image_base64,meta:`${image.width} × ${image.height} px`,downloadName:`${stem}_original_grayscale.png`},
    ...(result?.global ? [{title:'Global segmentation',base64:result.global.output_base64,meta:`${result.method} · ${typeof result.global.meta.threshold === 'number' ? `T ${result.global.meta.threshold}` : Array.isArray(result.global.meta.thresholds) ? `${result.global.meta.thresholds.length} thresholds` : 'Global'}`,downloadName:`${stem}_${result.method}_global.png`} as ImagePanelItem] : []),
    ...(result?.local ? [{title:'Local segmentation',base64:result.local.output_base64,meta:`${result.method} · ${typeof result.local.ms === 'number' ? `${result.local.ms.toFixed(2)} ms` : 'Local'}`,downloadName:`${stem}_${result.method}_local.png`} as ImagePanelItem] : []),
  ] : []
  const comparePairs:ImageComparisonPair[] = items.slice(1).map(output=>({id:output.title.startsWith('Global')?'original-global':'original-local',label:output.title.startsWith('Global')?'Original / Global':'Original / Local',left:items[0],right:output}))
  const globalItem=items.find(x=>x.title.startsWith('Global'))
  const localItem=items.find(x=>x.title.startsWith('Local'))
  if(globalItem&&localItem)comparePairs.push({id:'global-local',label:'Global / Local',left:globalItem,right:localItem})
  return <div className="workspace-layout">
    <button className="mobile-controls-toggle" onClick={()=>setSidebarOpen(!sidebarOpen)}>{sidebarOpen ? <ChevronUp size={16}/> : <ChevronDown size={16}/>} Parameters</button>
    <div className={`sidebar-wrap ${sidebarOpen?'sidebar-open':''}`}><ParameterSidebar params={params} setParams={updateParams} autoRun={autoRun} setAutoRun={setAutoRun} onApply={()=>image&&onRun({...params,image_id:image.image_id})} running={running}/></div>
    <main className={`lab-canvas method-${params.method}`}>
      {!image ? <div className="loading-workspace"><i className="spinner large"/><h2>Connecting to imaging backend</h2><p>Loading the synthetic sample and preparing your workspace…</p></div> : <>
        <div className="canvas-heading">
          <div>
            <span className="eyebrow">THRESHOLDING WORKSPACE</span>
            <h1>{image.filename}</h1>
            <p>{image.width} × {image.height} px <span>·</span> {params.mode === 'both' ? 'Global and local analysis' : `${params.mode} analysis`}</p>
            <div className="canvas-meta"><span className="status-chip"><b>{params.method}</b>{methodLabels[params.method]}</span><span className="status-chip">{params.mode} mode</span>{result && <span className="result-badge good">Last run · {result.method}</span>}</div>
          </div>
          <div className="run-indicator">{running && <><i className="spinner"/> Calculating</>}{result && <button className="save-snapshot-button" disabled={!canSaveSnapshot} onClick={onSaveSnapshot}><BookmarkPlus size={14}/> Save Snapshot</button>}</div>
        </div>
        <KpiRibbon result={result}/>
        <div className={`image-showcase count-${items.length}`}>{items.map((item,i)=><ImageCard key={`${item.title}-${i}`} item={item} loading={running && i>0} comparePairs={comparePairs} defaultPair={item.title.startsWith('Local')?'original-local':item.title.startsWith('Global')?'original-global':comparePairs[0]?.id}/>)}</div>
        <div className="diagnostics-grid"><HistogramChart image={image} result={result}/><GlobalDiagnosticChart method={params.method} result={result}/><LocalDiagnosticPanel method={params.method} result={result} imageFilename={image.filename}/></div>
      </>}
    </main>
  </div>
}
