import { useEffect, useRef, useState } from 'react'
import { AlertCircle, Play, ScanLine } from 'lucide-react'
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

type SelectOption = { value: string; label: string }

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
  const [params, setParams] = useState(initialParams)
  const [result, setResult] = useState<SegmentationResponse | null>(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [customMerging, setCustomMerging] = useState(false)
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    controllerRef.current?.abort()
    setResult(null)
    setError('')
    setRunning(false)
    setParams(current => ({ ...current, image_id: image?.image_id ?? '' }))
  }, [image?.image_id])

  useEffect(() => () => controllerRef.current?.abort(), [])

  const update = <K extends keyof SegmentationParams,>(key: K, value: SegmentationParams[K]) => {
    setResult(null)
    setParams(current => ({ ...current, [key]: value }))
  }

  const run = async () => {
    if (!image) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    const request = { ...params, image_id: image.image_id }
    setRunning(true)
    setError('')
    try {
      const nextResult = await api.segment(request, controller.signal)
      if (!controller.signal.aborted) setResult(nextResult)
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
  const resultIsKmeans = result?.algorithm === 'kmeans'
  const summary = result
    ? resultIsKmeans
      ? `${result.cluster_count} clusters · ${typeof result.meta.n_iter === 'number' ? `${result.meta.n_iter} iterations · ` : ''}${result.ms.toFixed(2)} ms`
      : `${result.cluster_count} modes · ${typeof result.meta.effective_seed_stride === 'number' ? `seed stride ${result.meta.effective_seed_stride} · ` : ''}${result.ms.toFixed(2)} ms`
    : null

  return <main className="segmentation-page">
    <div className="segmentation-heading"><div><span className="eyebrow">UNSUPERVISED SEGMENTATION</span><h1>{image?.filename ?? 'Segmentation workspace'}</h1><p>{image ? `${image.width} × ${image.height} px · ${params.feature_mode === 'auto' ? 'grayscale/color detected automatically' : `${params.feature_mode} features`}` : 'Upload an image or load the sample to begin.'}</p></div><button className="primary-button" disabled={!image || running} onClick={() => void run()}>{running ? <><i className="spinner"/> Segmenting…</> : <><Play size={14}/> Run segmentation</>}</button></div>
    <div className="segmentation-layout">
      <aside className="segmentation-controls">
        <section className="seg-control-section">
          <h2>Algorithm</h2>
          <SelectField label="Method" value={params.algorithm} disabled={disabled} options={[{ value: 'kmeans', label: 'K-Means' }, { value: 'mean_shift', label: 'Mean Shift' }]} onChange={value => {
            const algorithm = value as SegmentationParams['algorithm']
            setResult(null)
            setParams(current => ({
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
            setResult(null)
            setParams(current => ({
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
            <ToggleField label="Set custom mode merge radii" checked={customMerging} disabled={disabled} onChange={value => {
              setCustomMerging(value)
              setResult(null)
              setParams(current => ({
                ...current,
                merge_radius_s: value ? current.h_s / 2 : null,
                merge_radius_r: value ? current.h_r / 2 : null,
              }))
            }}/>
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
          <article className="segmentation-image-card"><div><b>Original image</b><small>{image.width} × {image.height} px</small></div><img src={imageSrc(source ?? '')} alt="Original image"/></article>
          <article className={`segmentation-image-card ${running ? 'segmentation-result-pending' : ''}`}><div><b>Label map</b><small>{result ? `${result.cluster_count} ${resultIsKmeans ? 'clusters' : 'modes'} · boundaries outlined` : 'Run segmentation to generate'}</small></div>{result ? <img src={imageSrc(result.label_map_base64)} alt="Colored segmentation label map with outlined boundaries"/> : <div className="segmentation-result-empty">{running ? <><i className="spinner large"/> Calculating labels…</> : 'Label map appears here'}</div>}</article>
          <article className={`segmentation-image-card ${running ? 'segmentation-result-pending' : ''}`}><div><b>{resultIsKmeans ? 'Reconstructed cluster image' : 'Reconstructed mode image'}</b><small>{summary ?? 'Run segmentation to generate'}</small></div>{result ? <img src={imageSrc(result.reconstructed_base64)} alt="Reconstructed segmentation image"/> : <div className="segmentation-result-empty">{running ? <><i className="spinner large"/> Reconstructing image…</> : 'Reconstructed image appears here'}</div>}</article>
        </div>}
      </section>
    </div>
  </main>
}
