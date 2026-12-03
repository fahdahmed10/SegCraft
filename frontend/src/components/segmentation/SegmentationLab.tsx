import { useEffect, useRef, useState } from 'react'
import { AlertCircle, Play, Plus, ScanLine, Trash2 } from 'lucide-react'
import type { ImageAsset, SegmentationParams, SegmentationResponse } from '../../types/api'
import { api, imageSrc } from '../../services/api'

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
}

type OutputSlot = {
  id: number
  params: SegmentationParams
  result: SegmentationResponse | null
  runParams: SegmentationParams | null
  dirty: boolean
}

type SelectOption = { value: string; label: string }

const algorithms: Array<{ value: SegmentationParams['algorithm']; label: string }> = [
  { value: 'kmeans', label: 'K-Means' },
  { value: 'mean_shift', label: 'Mean Shift' },
]

function createSlot(id: number, params: SegmentationParams): OutputSlot {
  return { id, params: { ...params }, result: null, runParams: null, dirty: false }
}

function formatRunSettings(slot: OutputSlot): string {
  if (!slot.result || !slot.runParams) return ''

  const { result, runParams } = slot
  const featureType = result.meta.grayscale === true
    ? `grayscale ${runParams.gray_feature_type}`
    : `color ${runParams.rgb_feature_type}`
  const featureSummary = `${featureType} · ${runParams.normalize_intensity ? 'normalized' : 'raw'}`
  const time = `${result.ms.toFixed(2)} ms`

  if (runParams.algorithm === 'kmeans') {
    return `K-Means · K=${runParams.n_clusters} · ${runParams.similarity_metric} · max ${runParams.max_iter} iters · tol=${runParams.tol} · ${featureSummary} · ${time}`
  }

  const effectiveStride = typeof result.meta.effective_seed_stride === 'number'
    ? result.meta.effective_seed_stride
    : runParams.seed_stride
  const mergeSpatial = runParams.merge_radius_s ?? runParams.h_s / 2
  const mergeRange = runParams.merge_radius_r ?? runParams.h_r / 2
  return `Mean Shift · h_s=${runParams.h_s} · h_r=${runParams.h_r} · stride=${effectiveStride} · merge=${mergeSpatial}/${mergeRange} · max ${runParams.max_iter} iters · tol=${runParams.tol} · ${featureSummary} · ${time}`
}

function SelectField({ label, value, options, onChange, disabled = false }: {
  label: string
  value: string
  options: SelectOption[]
  onChange: (value: string) => void
  disabled?: boolean
}) {
  return <label className={`seg-field ${disabled ? 'seg-field-disabled' : ''}`}><span>{label}</span><select value={value} disabled={disabled} onChange={event => onChange(event.target.value)}>{options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}</select></label>
}

function NumberField({ label, value, min, max, step = 1, onChange, disabled = false }: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (value: number) => void
  disabled?: boolean
}) {
  return <label className={`seg-field ${disabled ? 'seg-field-disabled' : ''}`}><span>{label}</span><input type="number" value={value} min={min} max={max} step={step} disabled={disabled} onChange={event => {
    const next = Number(event.target.value)
    if (Number.isFinite(next)) onChange(next)
  }}/></label>
}

function ToggleField({ label, checked, onChange, disabled = false }: {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
  disabled?: boolean
}) {
  return <label className={`seg-toggle ${disabled ? 'seg-field-disabled' : ''}`}><input type="checkbox" checked={checked} disabled={disabled} onChange={event => onChange(event.target.checked)}/><span>{label}</span></label>
}

export function SegmentationLab({ image }: { image: ImageAsset | null }) {
  const [slots, setSlots] = useState<OutputSlot[]>(() => [createSlot(1, initialParams)])
  const [selectedSlotId, setSelectedSlotId] = useState(1)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    controllerRef.current?.abort()
    setSlots([createSlot(1, { ...initialParams, image_id: image?.image_id ?? '' })])
    setSelectedSlotId(1)
    setError('')
    setRunning(false)
  }, [image?.image_id])

  useEffect(() => () => controllerRef.current?.abort(), [])

  const selectedSlot = slots.find(slot => slot.id === selectedSlotId)
    ?? createSlot(selectedSlotId, initialParams)
  const params = selectedSlot.params
  const customMerging = params.merge_radius_s !== null || params.merge_radius_r !== null

  const updateSelectedParams = (update: (current: SegmentationParams) => SegmentationParams) => {
    setSlots(current => current.map(slot => slot.id === selectedSlotId
      ? { ...slot, params: update(slot.params), dirty: true }
      : slot))
  }

  const update = <K extends keyof SegmentationParams,>(key: K, value: SegmentationParams[K]) => {
    updateSelectedParams(current => ({ ...current, [key]: value }))
  }

  const addSlot = () => {
    const id = Math.max(...slots.map(slot => slot.id), 0) + 1
    setSlots(current => [...current, createSlot(id, selectedSlot.params)])
    setSelectedSlotId(id)
    setError('')
  }

  const clearSelectedSlot = () => {
    setSlots(current => current.map(slot => slot.id === selectedSlotId
      ? { ...slot, result: null, runParams: null, dirty: false }
      : slot))
    setError('')
  }

  const run = async () => {
    if (!image) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    const targetSlotId = selectedSlot.id
    const request = { ...selectedSlot.params, image_id: image.image_id }
    setRunning(true)
    setError('')
    try {
      const nextResult = await api.segment(request, controller.signal)
      if (!controller.signal.aborted) {
        setSlots(current => current.map(slot => slot.id === targetSlotId
          ? { ...slot, result: nextResult, runParams: request, dirty: false }
          : slot))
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
  const isKmeans = params.algorithm === 'kmeans'
  const featureIsGray = params.feature_mode === 'grayscale'
  const source = image?.source_base64 ?? image?.image_base64
  const visibleSlots = slots.filter(slot => slot.result !== null || slot.id === selectedSlotId)

  return <main className="segmentation-page">
    <div className="segmentation-heading">
      <div>
        <span className="eyebrow">UNSUPERVISED SEGMENTATION</span>
        <h1>{image?.filename ?? 'Segmentation workspace'}</h1>
        <p>{image ? `${image.width} × ${image.height} px · ${params.feature_mode === 'auto' ? 'grayscale/color detected automatically' : `${params.feature_mode} features`}` : 'Upload an image or load the sample to begin.'}</p>
      </div>
      <button className="primary-button" disabled={!image || running} onClick={() => void run()}>
        {running ? <><i className="spinner"/> Segmenting…</> : <><Play size={14}/> Run segmentation to Slot {selectedSlot.id}</>}
      </button>
    </div>
    <div className="segmentation-layout">
      <aside className="segmentation-controls">
        <section className="seg-control-section">
          <h2>Output target</h2>
          <SelectField
            label="Target Output Slot"
            value={String(selectedSlotId)}
            disabled={disabled}
            options={slots.map(slot => ({
              value: String(slot.id),
              label: `Slot ${slot.id}${slot.result ? ` · ${slot.result.algorithm === 'kmeans' ? 'K-Means' : 'Mean Shift'}` : ''}`,
            }))}
            onChange={value => {
              setSelectedSlotId(Number(value))
              setError('')
            }}
          />
          <div className="segmentation-slot-actions">
            <button className="subtle-button" disabled={disabled} onClick={addSlot}><Plus size={13}/> Add slot</button>
            <button className="subtle-button" disabled={disabled || !selectedSlot.result} onClick={clearSelectedSlot}><Trash2 size={13}/> Clear result</button>
          </div>
          <p className="seg-control-hint">Each slot keeps its own parameters and result. A run replaces only the selected slot.</p>
        </section>
        <section className="seg-control-section">
          <h2>Algorithm</h2>
          <SelectField label="Method" value={params.algorithm} disabled={disabled} options={algorithms} onChange={value => {
            const algorithm = value as SegmentationParams['algorithm']
            updateSelectedParams(current => ({
              ...current,
              algorithm,
              max_iter: algorithm === 'kmeans' ? 100 : 10,
              tol: algorithm === 'kmeans' ? 0.0001 : 0.001,
            }))
          }}/>
        </section>
        <section className="seg-control-section">
          <h2>Feature options</h2>
          <SelectField label="Image handling" value={params.feature_mode} disabled={disabled} options={[{ value: 'auto', label: 'Auto-detect grayscale / color' }, { value: 'grayscale', label: 'Use grayscale features' }, { value: 'color', label: 'Use color features' }]} onChange={value => update('feature_mode', value as SegmentationParams['feature_mode'])}/>
          <SelectField label="Grayscale features" value={params.gray_feature_type} disabled={disabled || params.feature_mode === 'color'} options={[{ value: 'only_intensity', label: 'Intensity only' }, { value: 'intensity_position', label: 'Intensity + position' }]} onChange={value => update('gray_feature_type', value as SegmentationParams['gray_feature_type'])}/>
          <NumberField label="λ position weight" value={params.lambda_pos} min={0} max={10} step={0.01} disabled={disabled || params.feature_mode === 'color' || params.gray_feature_type === 'only_intensity'} onChange={value => update('lambda_pos', value)}/>
          <SelectField label="Color space" value={params.rgb_feature_type} disabled={disabled || featureIsGray} options={[{ value: 'RGB', label: 'RGB' }, { value: 'LAB', label: 'CIE LAB' }]} onChange={value => {
            const feature = value as SegmentationParams['rgb_feature_type']
            updateSelectedParams(current => ({
              ...current,
              rgb_feature_type: feature,
              h_r: feature === 'LAB' && current.rgb_feature_type !== 'LAB' ? 15 : feature === 'RGB' && current.rgb_feature_type !== 'RGB' ? 0.2 : current.h_r,
            }))
          }}/>
          <ToggleField label="Normalize intensity" checked={params.normalize_intensity} disabled={disabled} onChange={value => update('normalize_intensity', value)}/>
          {params.algorithm === 'mean_shift' && <p className="seg-control-hint">Mean Shift uses h_s for spatial weighting; λ position is used by K-Means feature vectors.</p>}
        </section>
        <section className="seg-control-section">
          <h2>{isKmeans ? 'K-Means parameters' : 'Mean Shift parameters'}</h2>
          {isKmeans ? <>
            <NumberField label="Clusters (K)" value={params.n_clusters} min={1} max={64} disabled={disabled} onChange={value => update('n_clusters', Math.round(value))}/>
            <SelectField label="Similarity metric" value={params.similarity_metric} disabled={disabled} options={['Euclidean', 'Mahalanobis', 'Cosine', 'Manhattan'].map(value => ({ value, label: value }))} onChange={value => update('similarity_metric', value as SegmentationParams['similarity_metric'])}/>
            <NumberField label="Random seed" value={params.random_state ?? 42} min={0} max={2147483647} disabled={disabled} onChange={value => update('random_state', Math.round(value))}/>
          </> : <>
            <NumberField label="Spatial bandwidth (h_s px)" value={params.h_s} min={0.01} max={128} step={0.5} disabled={disabled} onChange={value => update('h_s', value)}/>
            <NumberField label="Range bandwidth (h_r)" value={params.h_r} min={0.001} max={1000} step={0.01} disabled={disabled} onChange={value => update('h_r', value)}/>
            <NumberField label="Seed stride (px)" value={params.seed_stride} min={1} max={1024} disabled={disabled} onChange={value => update('seed_stride', Math.round(value))}/>
            <ToggleField label="Set custom mode merge radii" checked={customMerging} disabled={disabled} onChange={value => updateSelectedParams(current => ({
              ...current,
              merge_radius_s: value ? current.h_s / 2 : null,
              merge_radius_r: value ? current.h_r / 2 : null,
            }))}/>
            {customMerging && <>
              <NumberField label="Spatial merge radius" value={params.merge_radius_s ?? params.h_s / 2} min={0} max={512} step={0.5} disabled={disabled} onChange={value => update('merge_radius_s', value)}/>
              <NumberField label="Range merge radius" value={params.merge_radius_r ?? params.h_r / 2} min={0} max={1000} step={0.01} disabled={disabled} onChange={value => update('merge_radius_r', value)}/>
            </>}
          </>}
          <NumberField label="Maximum iterations" value={params.max_iter} min={1} max={500} disabled={disabled} onChange={value => update('max_iter', Math.round(value))}/>
          <NumberField label="Convergence tolerance" value={params.tol} min={0} max={10} step={0.0001} disabled={disabled} onChange={value => update('tol', value)}/>
        </section>
      </aside>
      <section className="segmentation-results">
        {error && <div className="segmentation-error" role="alert"><AlertCircle size={16}/><span>{error}</span></div>}
        {!image ? <div className="segmentation-empty"><ScanLine size={24}/><b>No image selected</b><span>Use Upload or Sample in the top bar to select an image.</span></div> : <div className="segmentation-image-grid">
          <article className="segmentation-image-card">
            <div><b>Original image</b><small>{image.width} × {image.height} px</small></div>
            <img src={imageSrc(source ?? '')} alt="Original image"/>
          </article>
          {visibleSlots.map(slot => {
            const isTarget = slot.id === selectedSlotId
            const slotIsRunning = running && isTarget
            const resultIsKmeans = (slot.result?.algorithm ?? slot.params.algorithm) === 'kmeans'
            const outputs = [
              { key: 'labels', title: 'Label map', value: slot.result?.label_map_base64, alt: 'Colored segmentation label map with outlined boundaries', detail: slot.result ? `${slot.result.cluster_count} ${resultIsKmeans ? 'clusters' : 'modes'} · boundaries outlined` : 'Labels appear here' },
              { key: 'reconstruction', title: resultIsKmeans ? 'Reconstructed cluster image' : 'Reconstructed mode image', value: slot.result?.reconstructed_base64, alt: 'Reconstructed segmentation image', detail: slot.result ? `${slot.result.ms.toFixed(2)} ms` : 'Reconstructed image appears here' },
            ]
            return <section className={`segmentation-output-slot ${isTarget ? 'segmentation-output-slot-target' : ''}`} key={slot.id}>
              <div className="segmentation-output-heading">
                <div>
                  <b>Output {slot.id}{isTarget ? ' · Target' : ''}</b>
                  <small>{slot.result ? formatRunSettings(slot) : `Empty · next run will use ${slot.params.algorithm === 'kmeans' ? 'K-Means' : 'Mean Shift'} settings`}</small>
                </div>
                {slot.dirty && slot.result && <span className="segmentation-slot-dirty">Edited · rerun to replace</span>}
                {slotIsRunning && <span className="segmentation-slot-dirty">Running…</span>}
              </div>
              <div className="segmentation-slot-images">
                {outputs.map(output => <article className="segmentation-image-card" key={output.key}>
                  <div><b>{output.title}</b><small>{output.detail}</small></div>
                  {output.value
                    ? <img src={imageSrc(output.value)} alt={output.alt}/>
                    : <div className="segmentation-result-empty">{slotIsRunning ? <><i className="spinner large"/> Calculating output…</> : 'Run segmentation to fill this slot'}</div>}
                </article>)}
              </div>
            </section>
          })}
        </div>}
      </section>
    </div>
  </main>
}
