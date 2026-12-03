import { useEffect, useRef, useState, type MouseEvent } from 'react'
import {
  AlertCircle,
  CircleDot,
  Crosshair,
  Download,
  Expand,
  GitMerge,
  Play,
  Plus,
  RotateCcw,
  ScanLine,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  type LucideIcon,
} from 'lucide-react'
import type { ImageAsset, SegmentationAlgorithm, SegmentationParams, SegmentationResponse } from '../../types/api'
import { api, imageSrc } from '../../services/api'
import { ImageLightbox, type LightboxItem } from '../thresholding/ImageLightbox'
import { SplitCompareView } from '../thresholding/SplitCompareView'

const initialParams: SegmentationParams = {
  image_id: '',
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
  merge_radius_s: null,
  merge_radius_r: null,
  threshold: null,
  connectivity: 8,
  compare: 'region_mean',
  smooth_sigma: 1,
  min_region_size: 100,
  seeds: [],
  n_superpixels: 300,
  compactness: 10,
  linkage: 'ward',
  distance_threshold: null,
  adjacent_only: true,
}

type OutputSlot = {
  id: number
  params: SegmentationParams
  result: SegmentationResponse | null
  runParams: SegmentationParams | null
  dirty: boolean
}

type OutputView = 'labels' | 'reconstruction' | 'split'
type SelectOption = { value: string; label: string }

type AlgorithmCard = {
  value: SegmentationAlgorithm
  label: string
  short: string
  description: string
  icon: LucideIcon
}

const algorithmCards: AlgorithmCard[] = [
  { value: 'kmeans', label: 'K-Means', short: 'Centroid clusters', description: 'Partition the feature space into K compact clusters.', icon: CircleDot },
  { value: 'mean_shift', label: 'Mean Shift', short: 'Density modes', description: 'Find modes with a spatial and range kernel.', icon: Sparkles },
  { value: 'region_growing', label: 'Region Growing', short: 'Seeded regions', description: 'Grow connected regions from seeds or automatic seeds.', icon: Crosshair },
  { value: 'agglomerative', label: 'Agglomerative', short: 'Merge superpixels', description: 'Build SLIC superpixels, then merge them into regions.', icon: GitMerge },
]

const algorithmLabels: Record<SegmentationAlgorithm, string> = {
  kmeans: 'K-Means',
  mean_shift: 'Mean Shift',
  region_growing: 'Region Growing',
  agglomerative: 'Agglomerative',
}

function createSlot(id: number, params: SegmentationParams): OutputSlot {
  return { id, params: { ...params, seeds: [...params.seeds] }, result: null, runParams: null, dirty: false }
}

function formatRunSettings(slot: OutputSlot): string {
  if (!slot.result || !slot.runParams) return ''
  const { result, runParams } = slot
  const featureType = result.meta.grayscale === true
    ? `grayscale ${runParams.gray_feature_type}`
    : `color ${runParams.rgb_feature_type}`
  const featureSummary = `${featureType} · ${runParams.normalize_intensity ? 'normalized' : 'raw'}`
  const time = `${result.ms.toFixed(2)} ms`
  if (runParams.algorithm === 'kmeans') return `K-Means · K=${runParams.n_clusters} · ${runParams.similarity_metric} · ${featureSummary} · ${time}`
  if (runParams.algorithm === 'region_growing') {
    const threshold = typeof result.meta.threshold === 'number' ? result.meta.threshold : runParams.threshold
    const seedCount = typeof result.meta.n_seeds === 'number' ? result.meta.n_seeds : runParams.seeds.length
    const seedMode = result.meta.seed_mode === 'interactive' ? `${seedCount} seeds` : 'automatic seeds'
    return `Region Growing · T=${threshold} · ${runParams.connectivity}-conn · ${runParams.compare} · ${seedMode} · ${featureSummary} · ${time}`
  }
  if (runParams.algorithm === 'agglomerative') {
    const distance = runParams.distance_threshold !== null ? ` · dist≤${runParams.distance_threshold}` : ''
    return `Agglomerative · ${runParams.n_superpixels} superpixels · ${runParams.linkage} · K=${runParams.n_clusters}${distance} · ${featureSummary} · ${time}`
  }
  const effectiveStride = typeof result.meta.effective_seed_stride === 'number' ? result.meta.effective_seed_stride : runParams.seed_stride
  return `Mean Shift · h_s=${runParams.h_s} · h_r=${runParams.h_r} · stride=${effectiveStride} · ${featureSummary} · ${time}`
}

function featureLabel(params: SegmentationParams) {
  if (params.feature_mode === 'auto') return 'Auto-detected features'
  if (params.feature_mode === 'grayscale') return params.gray_feature_type === 'only_intensity' ? 'Grayscale · intensity' : 'Grayscale · intensity + position'
  return `Color · ${params.rgb_feature_type}`
}

function SelectField({ label, value, options, onChange, disabled = false }: { label: string; value: string; options: SelectOption[]; onChange: (value: string) => void; disabled?: boolean }) {
  return <label className={`seg-field ${disabled ? 'seg-field-disabled' : ''}`}><span>{label}</span><select value={value} disabled={disabled} onChange={event => onChange(event.target.value)}>{options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}</select></label>
}

function NumberField({ label, value, min, max, step = 1, onChange, disabled = false }: { label: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void; disabled?: boolean }) {
  return <label className={`seg-field ${disabled ? 'seg-field-disabled' : ''}`}><span>{label}</span><input type="number" value={value} min={min} max={max} step={step} disabled={disabled} onChange={event => { const next = Number(event.target.value); if (Number.isFinite(next)) onChange(next) }}/></label>
}

function ToggleField({ label, checked, onChange, disabled = false }: { label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean }) {
  return <label className={`seg-toggle ${disabled ? 'seg-field-disabled' : ''}`}><input type="checkbox" checked={checked} disabled={disabled} onChange={event => onChange(event.target.checked)}/><span>{label}</span></label>
}

export function SegmentationLab({ image }: { image: ImageAsset | null }) {
  const [slots, setSlots] = useState<OutputSlot[]>(() => [createSlot(1, initialParams)])
  const [selectedSlotId, setSelectedSlotId] = useState(1)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [outputView, setOutputView] = useState<OutputView>('labels')
  const [lightbox, setLightbox] = useState<LightboxItem | null>(null)
  const [controlsOpen, setControlsOpen] = useState(false)
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    controllerRef.current?.abort()
    setSlots([createSlot(1, { ...initialParams, image_id: image?.image_id ?? '' })])
    setSelectedSlotId(1)
    setOutputView('labels')
    setError('')
    setRunning(false)
  }, [image?.image_id])

  useEffect(() => () => controllerRef.current?.abort(), [])

  const selectedSlot = slots.find(slot => slot.id === selectedSlotId) ?? createSlot(selectedSlotId, initialParams)
  const params = selectedSlot.params
  const activeResult = selectedSlot.result
  const activeRunParams = selectedSlot.runParams ?? params
  const customMerging = params.merge_radius_s !== null || params.merge_radius_r !== null

  const updateSelectedParams = (update: (current: SegmentationParams) => SegmentationParams) => {
    setSlots(current => current.map(slot => slot.id === selectedSlotId ? { ...slot, params: update(slot.params), dirty: true } : slot))
  }

  const update = <K extends keyof SegmentationParams,>(key: K, value: SegmentationParams[K]) => {
    updateSelectedParams(current => ({ ...current, [key]: value }))
  }

  const addSlot = () => {
    const id = Math.max(...slots.map(slot => slot.id), 0) + 1
    setSlots(current => [...current, createSlot(id, selectedSlot.params)])
    setSelectedSlotId(id)
    setOutputView('labels')
    setError('')
  }

  const clearSelectedSlot = () => {
    setSlots(current => current.map(slot => slot.id === selectedSlotId ? { ...slot, result: null, runParams: null, dirty: false } : slot))
    setOutputView('labels')
    setError('')
  }

  const selectSlot = (id: number) => {
    setSelectedSlotId(id)
    setOutputView('labels')
    setError('')
  }

  const run = async () => {
    if (!image) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    const targetSlotId = selectedSlot.id
    const request: SegmentationParams = { ...selectedSlot.params, image_id: image.image_id, seeds: [...selectedSlot.params.seeds] }
    setRunning(true)
    setError('')
    try {
      const nextResult = await api.segment(request, controller.signal)
      if (!controller.signal.aborted) {
        setSlots(current => current.map(slot => slot.id === targetSlotId ? { ...slot, result: nextResult, runParams: request, dirty: false } : slot))
        setOutputView('labels')
      }
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Segmentation failed.')
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setRunning(false)
      }
    }
  }

  const disabled = running

  const addSeed = (event: MouseEvent<HTMLImageElement>) => {
    if (!image || disabled || params.algorithm !== 'region_growing') return
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    const col = Math.floor(((event.clientX - rect.left) / rect.width) * image.width)
    const row = Math.floor(((event.clientY - rect.top) / rect.height) * image.height)
    if (col < 0 || col >= image.width || row < 0 || row >= image.height) return
    updateSelectedParams(current => {
      if (current.seeds.some(([seedRow, seedCol]) => seedRow === row && seedCol === col)) return current
      return { ...current, seeds: [...current.seeds, [row, col]], dirty: true }
    })
  }

  const removeSeed = (index: number) => updateSelectedParams(current => ({ ...current, seeds: current.seeds.filter((_, seedIndex) => seedIndex !== index) }))
  const undoSeed = () => updateSelectedParams(current => ({ ...current, seeds: current.seeds.slice(0, -1) }))
  const clearSeeds = () => updateSelectedParams(current => ({ ...current, seeds: [] }))

  const resetMethod = () => {
    updateSelectedParams(current => {
      if (current.algorithm === 'kmeans') return { ...current, n_clusters: 3, similarity_metric: 'Euclidean', max_iter: 100, tol: 0.0001, random_state: 42 }
      if (current.algorithm === 'mean_shift') return { ...current, h_s: 8, h_r: 0.2, seed_stride: 20, merge_radius_s: null, merge_radius_r: null, max_iter: 10, tol: 0.001 }
      if (current.algorithm === 'region_growing') return { ...current, threshold: null, connectivity: 8, compare: 'region_mean', smooth_sigma: 1, min_region_size: 100, seeds: [] }
      return { ...current, n_superpixels: 300, compactness: 10, linkage: 'ward', n_clusters: 6, distance_threshold: null, adjacent_only: true }
    })
  }

  const isKmeans = params.algorithm === 'kmeans'
  const isMeanShift = params.algorithm === 'mean_shift'
  const isRegionGrowing = params.algorithm === 'region_growing'
  const isAgglomerative = params.algorithm === 'agglomerative'
  const featureIsGray = params.feature_mode === 'grayscale'
  const autoThreshold = params.threshold === null
  const defaultThreshold = params.rgb_feature_type === 'LAB' ? 10 : 0.08
  const source = image?.source_base64 ?? image?.image_base64 ?? ''
  const stem = image?.filename.replace(/\.[^.]+$/,'').toLowerCase().replace(/[^a-z0-9]+/g,'_') ?? 'image'

  const resultUnit = activeResult?.algorithm === 'kmeans' ? 'clusters' : activeResult?.algorithm === 'mean_shift' ? 'modes' : 'regions'
  const resultFeature = activeResult?.meta.grayscale === true ? `Grayscale · ${activeRunParams.gray_feature_type}` : `Color · ${activeRunParams.rgb_feature_type}`
  const resultSeedCount = activeResult && typeof activeResult.meta.n_seeds === 'number' ? activeResult.meta.n_seeds : activeRunParams.seeds.length
  const resultSeedMode = activeResult?.algorithm === 'region_growing' ? (activeRunParams.seeds.length ? `${resultSeedCount} manual seeds` : 'Automatic seeds') : ''

  const download = (base64: string, name: string) => {
    const anchor = document.createElement('a')
    anchor.href = imageSrc(base64)
    anchor.download = name
    anchor.click()
  }

  const inspect = (base64: string, title: string) => setLightbox({ src: imageSrc(base64), title })

  return <main className="segmentation-page">
    <div className="segmentation-heading">
      <div>
        <span className="eyebrow">UNSUPERVISED SEGMENTATION</span>
        <h1>{image?.filename ?? 'Segmentation workspace'}</h1>
        <p>{image ? `${image.width} × ${image.height} px · ${featureLabel(params)}` : 'Upload an image or load the sample to begin.'}</p>
      </div>
      <div className="segmentation-heading-actions">
        <span className="seg-run-status">{running ? <><i className="spinner"/> Running</> : activeResult ? <>Last run <b>{activeResult.ms.toFixed(1)} ms</b></> : <>Ready <b>Slot {selectedSlot.id}</b></>}</span>
        <button className="seg-mobile-toggle" aria-expanded={controlsOpen} onClick={() => setControlsOpen(!controlsOpen)}><SlidersHorizontal size={14}/>{controlsOpen ? 'Hide controls' : 'Controls'}</button>
        <button className="primary-button" disabled={!image || running} onClick={() => void run()}>{running ? <><i className="spinner"/> Segmenting…</> : <><Play size={14}/> Run to Slot {selectedSlot.id}</>}</button>
      </div>
    </div>

    <div className="segmentation-layout">
      <aside className={`segmentation-controls ${controlsOpen ? 'open' : ''}`}>
        <section className="seg-control-section">
          <div className="seg-section-head"><h2>Output target</h2><span className="seg-count">{slots.length} slots</span></div>
          <SelectField label="Target output slot" value={String(selectedSlotId)} disabled={disabled} options={slots.map(slot => ({ value: String(slot.id), label: `Slot ${slot.id}${slot.result ? ` · ${algorithmLabels[slot.result.algorithm]}` : ''}` }))} onChange={value => selectSlot(Number(value))}/>
          <div className="seg-slot-actions">
            <button className="subtle-button" disabled={disabled} onClick={addSlot}><Plus size={13}/> Add slot</button>
            <button className="subtle-button" disabled={disabled || !activeResult} onClick={clearSelectedSlot}><Trash2 size={13}/> Clear result</button>
          </div>
          <p className="seg-control-hint">Each slot keeps its own parameters and output. A run replaces only the selected slot.</p>
        </section>

        <section className="seg-control-section">
          <div className="seg-section-head"><h2>Algorithm</h2><span className="seg-count">{algorithmLabels[params.algorithm]}</span></div>
          <div className="seg-method-grid">{algorithmCards.map(({ value, label, short, description, icon: Icon }) => <button key={value} className={`seg-method-card ${params.algorithm === value ? 'chosen' : ''}`} aria-pressed={params.algorithm === value} onClick={() => {
            updateSelectedParams(current => {
              const next: SegmentationParams = {
                ...current,
                algorithm: value,
                max_iter: value === 'kmeans' ? 100 : value === 'mean_shift' ? 10 : current.max_iter,
                tol: value === 'kmeans' ? 0.0001 : value === 'mean_shift' ? 0.001 : current.tol,
                n_clusters: value === 'agglomerative' ? 6 : value === 'kmeans' ? 3 : current.n_clusters,
              }
              if (value !== 'region_growing') next.seeds = []
              return next
            })
          }}><span className="seg-method-icon"><Icon size={14}/></span><b>{label}</b><span>{short}</span><small>{description}</small></button>)}</div>
        </section>

        <section className="seg-control-section">
          <div className="seg-section-head"><h2>Feature options</h2><span className="seg-count">{featureLabel(params)}</span></div>
          <SelectField label="Image handling" value={params.feature_mode} disabled={disabled} options={[{ value: 'auto', label: 'Auto-detect grayscale / color' }, { value: 'grayscale', label: 'Use grayscale features' }, { value: 'color', label: 'Use color features' }]} onChange={value => update('feature_mode', value as SegmentationParams['feature_mode'])}/>
          <SelectField label="Grayscale features" value={params.gray_feature_type} disabled={disabled || params.feature_mode === 'color'} options={[{ value: 'only_intensity', label: 'Intensity only' }, { value: 'intensity_position', label: 'Intensity + position' }]} onChange={value => update('gray_feature_type', value as SegmentationParams['gray_feature_type'])}/>
          <NumberField label="λ position weight" value={params.lambda_pos} min={0} max={10} step={0.01} disabled={disabled || params.feature_mode === 'color' || params.gray_feature_type === 'only_intensity'} onChange={value => update('lambda_pos', value)}/>
          <SelectField label="Color space" value={params.rgb_feature_type} disabled={disabled || featureIsGray} options={[{ value: 'RGB', label: 'RGB' }, { value: 'LAB', label: 'CIE LAB' }]} onChange={value => {
            const feature = value as SegmentationParams['rgb_feature_type']
            updateSelectedParams(current => {
              const next: SegmentationParams = {
                ...current,
                rgb_feature_type: feature,
                h_r: feature === 'LAB' && current.rgb_feature_type !== 'LAB' ? 15 : feature === 'RGB' && current.rgb_feature_type !== 'RGB' ? 0.2 : current.h_r,
              }
              if (current.algorithm === 'region_growing' && current.threshold !== null) next.threshold = feature === 'LAB' ? 10 : 0.08
              return next
            })
          }}/>
          <ToggleField label="Normalize intensity" checked={params.normalize_intensity} disabled={disabled} onChange={value => update('normalize_intensity', value)}/>
          {isMeanShift && <p className="seg-control-hint">Mean Shift uses h_s for spatial weighting; λ position is used by K-Means feature vectors.</p>}
          {isRegionGrowing && <p className="seg-control-hint">Region growing uses the appearance channels: gray intensity, or RGB/LAB colour. Auto threshold is 0.08 for gray/RGB and 10 for LAB.</p>}
          {isAgglomerative && <p className="seg-control-hint">Agglomerative builds SLIC superpixels from the appearance channels, then merges them. Adjacent-only keeps every region connected.</p>}
        </section>

        <section className="seg-control-section">
          <div className="seg-section-head"><h2>{algorithmLabels[params.algorithm]} parameters</h2><button className="text-button" onClick={resetMethod}><RotateCcw size={12}/> Reset</button></div>
          {isKmeans && <>
            <NumberField label="Clusters (K)" value={params.n_clusters} min={1} max={64} disabled={disabled} onChange={value => update('n_clusters', Math.round(value))}/>
            <SelectField label="Similarity metric" value={params.similarity_metric} disabled={disabled} options={['Euclidean', 'Mahalanobis', 'Cosine', 'Manhattan'].map(value => ({ value, label: value }))} onChange={value => update('similarity_metric', value as SegmentationParams['similarity_metric'])}/>
            <NumberField label="Random seed" value={params.random_state ?? 42} min={0} max={2147483647} disabled={disabled} onChange={value => update('random_state', Math.round(value))}/>
          </>}
          {isMeanShift && <>
            <NumberField label="Spatial bandwidth (h_s px)" value={params.h_s} min={0.01} max={128} step={0.5} disabled={disabled} onChange={value => update('h_s', value)}/>
            <NumberField label="Range bandwidth (h_r)" value={params.h_r} min={0.001} max={1000} step={0.01} disabled={disabled} onChange={value => update('h_r', value)}/>
            <NumberField label="Seed stride (px)" value={params.seed_stride} min={1} max={1024} disabled={disabled} onChange={value => update('seed_stride', Math.round(value))}/>
            <ToggleField label="Set custom mode merge radii" checked={customMerging} disabled={disabled} onChange={value => updateSelectedParams(current => ({ ...current, merge_radius_s: value ? current.h_s / 2 : null, merge_radius_r: value ? current.h_r / 2 : null }))}/>
            {customMerging && <>
              <NumberField label="Spatial merge radius" value={params.merge_radius_s ?? params.h_s / 2} min={0} max={512} step={0.5} disabled={disabled} onChange={value => update('merge_radius_s', value)}/>
              <NumberField label="Range merge radius" value={params.merge_radius_r ?? params.h_r / 2} min={0} max={1000} step={0.01} disabled={disabled} onChange={value => update('merge_radius_r', value)}/>
            </>}
          </>}
          {isRegionGrowing && <>
            <ToggleField label="Pick threshold from feature scale" checked={autoThreshold} disabled={disabled} onChange={value => update('threshold', value ? null : defaultThreshold)}/>
            <NumberField label="Threshold (T)" value={params.threshold ?? defaultThreshold} min={0} max={1000} step={0.01} disabled={disabled || autoThreshold} onChange={value => update('threshold', value)}/>
            <SelectField label="Connectivity" value={String(params.connectivity)} disabled={disabled} options={[{ value: '4', label: '4-connected' }, { value: '8', label: '8-connected' }]} onChange={value => update('connectivity', value === '8' ? 8 : 4)}/>
            <SelectField label="Compare against" value={params.compare} disabled={disabled} options={[{ value: 'region_mean', label: 'Running region mean' }, { value: 'seed', label: 'Seed value' }, { value: 'neighbor', label: 'Neighbour pixel' }]} onChange={value => update('compare', value as SegmentationParams['compare'])}/>
            <NumberField label="Smoothing sigma" value={params.smooth_sigma} min={0} max={20} step={0.1} disabled={disabled} onChange={value => update('smooth_sigma', value)}/>
            <NumberField label="Minimum region size (auto)" value={params.min_region_size} min={0} max={1000000} disabled={disabled} onChange={value => update('min_region_size', Math.round(value))}/>
            <p className="seg-control-hint">Click the source image to add seeds. With no seeds, region growing runs automatically. Minimum region size applies only in automatic mode.</p>
          </>}
          {isAgglomerative && <>
            <NumberField label="Superpixels" value={params.n_superpixels} min={8} max={1000} disabled={disabled} onChange={value => update('n_superpixels', Math.round(value))}/>
            <NumberField label="Compactness" value={params.compactness} min={0.01} max={1000} step={0.1} disabled={disabled} onChange={value => update('compactness', value)}/>
            <SelectField label="Linkage" value={params.linkage} disabled={disabled} options={[{ value: 'single', label: 'Single' }, { value: 'complete', label: 'Complete' }, { value: 'average', label: 'Average' }, { value: 'ward', label: 'Ward' }]} onChange={value => update('linkage', value as SegmentationParams['linkage'])}/>
            <NumberField label="Clusters (K)" value={params.n_clusters} min={1} max={64} disabled={disabled} onChange={value => update('n_clusters', Math.round(value))}/>
            <ToggleField label="Use distance threshold" checked={params.distance_threshold !== null} disabled={disabled} onChange={value => update('distance_threshold', value ? 10 : null)}/>
            {params.distance_threshold !== null && <NumberField label="Maximum merge distance" value={params.distance_threshold} min={0} max={1000000} step={0.1} disabled={disabled} onChange={value => update('distance_threshold', value)}/>}
            <ToggleField label="Only merge adjacent superpixels" checked={params.adjacent_only} disabled={disabled} onChange={value => update('adjacent_only', value)}/>
          </>}
          {(isKmeans || isMeanShift) && <>
            <NumberField label="Maximum iterations" value={params.max_iter} min={1} max={500} disabled={disabled} onChange={value => update('max_iter', Math.round(value))}/>
            <NumberField label="Convergence tolerance" value={params.tol} min={0} max={10} step={0.0001} disabled={disabled} onChange={value => update('tol', value)}/>
          </>}
        </section>

        <div className="seg-config-summary">
          <span className="seg-summary-chip">Feature <strong>{featureLabel(params)}</strong></span>
          <span className="seg-summary-chip">Normalize <strong>{params.normalize_intensity ? 'on' : 'off'}</strong></span>
          {isRegionGrowing && <span className="seg-summary-chip">Seeds <strong>{params.seeds.length ? params.seeds.length : 'auto'}</strong></span>}
        </div>

        <div className="segmentation-runbar">
          <button className="icon-button" onClick={resetMethod} disabled={disabled} title="Reset current method parameters" aria-label="Reset current method parameters"><RotateCcw size={14}/></button>
          <button className="primary-button" disabled={!image || running} onClick={() => void run()}>{running ? <><i className="spinner"/> Segmenting…</> : <><Play size={14}/> Run segmentation to Slot {selectedSlot.id}</>}</button>
        </div>
      </aside>

      <section className="segmentation-results">
        {error && <div className="segmentation-error" role="alert"><AlertCircle size={16}/><span>{error}</span></div>}
        {!image ? <div className="segmentation-empty"><ScanLine size={24}/><b>No image selected</b><span>Use Upload or Sample in the top bar to select an image.</span></div> : <>
          <div className="seg-slot-tabs">
            {slots.map(slot => <button key={slot.id} className={`seg-slot-tab ${slot.id === selectedSlotId ? 'selected' : ''}`} onClick={() => selectSlot(slot.id)}><span>Slot {slot.id}</span><small>{algorithmLabels[slot.result?.algorithm ?? slot.params.algorithm]}</small>{slot.dirty && slot.result && <i className="seg-slot-tab-dirty" title="Settings changed since last run"/>}</button>)}
            <button className="subtle-button seg-add-slot" disabled={disabled} onClick={addSlot}><Plus size={12}/> New slot</button>
          </div>

          <div className="seg-results-grid">
            <div className="seg-left-stack">
              <article className="seg-source-card">
                <div className="seg-card-head"><div><b>Source image</b><small>{image.width} × {image.height} px{isRegionGrowing ? ' · click to add seeds' : ' · visual reference'}</small></div><span className={`seg-mode-badge ${params.seeds.length ? 'manual' : 'auto'}`}>{isRegionGrowing ? (params.seeds.length ? `${params.seeds.length} seeds` : 'Auto seeds') : 'Reference'}</span></div>
                <div className={`seg-source-frame ${isRegionGrowing ? 'seeding' : ''}`}>
                  <div className="seg-source-image-wrap">
                    <img src={imageSrc(source)} alt="Source image for segmentation" onClick={addSeed}/>
                    {params.seeds.map(([row, col], index) => <span key={`${row}-${col}`} className="seg-seed-marker" style={{ left: `${(col / image.width) * 100}%`, top: `${(row / image.height) * 100}%` }} title={`Seed ${index + 1} · row ${row}, col ${col}`}>{index + 1}</span>)}
                    {isRegionGrowing && <span className="seg-seed-hint"><Crosshair size={11}/> Click to place a seed</span>}
                  </div>
                </div>
              </article>

              {isRegionGrowing && <div className="seg-seed-panel">
                <div className="seg-seed-panel-head"><b>Manual seed workflow</b><span className={`seg-mode-badge ${params.seeds.length ? 'manual' : 'auto'}`}>{params.seeds.length ? `${params.seeds.length} placed` : 'Automatic'}</span></div>
                {params.seeds.length ? <div className="seg-seed-list">{params.seeds.map(([row, col], index) => <div className="seg-seed-item" key={`${row}-${col}`}><b>{index + 1}</b><span>row {row} · col {col}</span><button onClick={() => removeSeed(index)} title={`Remove seed ${index + 1}`} aria-label={`Remove seed ${index + 1}`}><Trash2 size={11}/></button></div>)}</div> : <div className="seg-seed-empty">No manual seeds. Region growing will choose seeds automatically. Click the source image to switch to manual seeding.</div>}
                <div className="seg-seed-actions">
                  <button className="subtle-button" disabled={disabled || !params.seeds.length} onClick={undoSeed}><Undo2 size={12}/> Undo last</button>
                  <button className="subtle-button" disabled={disabled || !params.seeds.length} onClick={clearSeeds}><Trash2 size={12}/> Clear all</button>
                </div>
              </div>}
            </div>

            <div className="seg-right-stack">
              <section className="seg-result-stage">
                {activeResult ? <>
                  <div className="seg-result-head"><div><b>{algorithmLabels[activeResult.algorithm]} output</b><small>{formatRunSettings(selectedSlot)}</small></div><div className="seg-result-actions"><button className="icon-button" title="Download label map" aria-label="Download label map" onClick={() => download(activeResult.label_map_base64, `${stem}_slot${selectedSlot.id}_labels.png`)}><Download size={14}/></button><button className="icon-button" title="Inspect label map" aria-label="Inspect label map" onClick={() => inspect(activeResult.label_map_base64, `Slot ${selectedSlot.id} · Label map`)}><Expand size={14}/></button></div></div>
                  <div className="seg-metric-row"><span className="seg-metric-chip"><strong>{activeResult.cluster_count}</strong> {resultUnit}</span><span className="seg-metric-chip"><strong>{activeResult.ms.toFixed(2)}</strong> ms</span><span className="seg-metric-chip"><strong>{resultFeature}</strong></span>{resultSeedMode && <span className="seg-metric-chip"><strong>{resultSeedMode}</strong></span>}{selectedSlot.dirty && <span className="seg-metric-chip" style={{ color: 'var(--amber)' }}>Edited · rerun to replace</span>}</div>
                  <div className="seg-view-tabs"><button className={outputView === 'labels' ? 'selected' : ''} onClick={() => setOutputView('labels')}>Label map</button><button className={outputView === 'reconstruction' ? 'selected' : ''} onClick={() => setOutputView('reconstruction')}>Reconstruction</button><button className={outputView === 'split' ? 'selected' : ''} onClick={() => setOutputView('split')}>Split compare</button></div>
                  <div className="seg-result-body">
                    {outputView === 'labels' && <img src={imageSrc(activeResult.label_map_base64)} alt="Colored segmentation label map with outlined boundaries"/>}
                    {outputView === 'reconstruction' && <img src={imageSrc(activeResult.reconstructed_base64)} alt="Reconstructed segmentation image"/>}
                    {outputView === 'split' && <SplitCompareView left={imageSrc(source)} right={imageSrc(activeResult.label_map_base64)} leftLabel="Original" rightLabel="Label map"/>}
                  </div>
                </> : <div className="seg-result-empty"><ScanLine size={24}/><b>Slot {selectedSlot.id} is ready</b><span>Run segmentation to see the label map, reconstruction, and split comparison.</span></div>}
              </section>
            </div>
          </div>
        </>}
      </section>
    </div>
    <ImageLightbox item={lightbox} onClose={() => setLightbox(null)}/>
  </main>
}
