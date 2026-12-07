import { useCallback, useEffect, useRef, useState } from 'react'
import type { DragEvent } from 'react'
import { CheckCircle2, Info, TriangleAlert, X } from 'lucide-react'
import { comparisonDefaults, thresholdDefaults } from './constants/methods'
import { BackendStatusBanner } from './components/layout/BackendStatusBanner'
import { Header } from './components/layout/Header'
import { HistoryDrawer } from './components/layout/HistoryDrawer'
import { ImageUploaderModal } from './components/layout/ImageUploaderModal'
import { SplashScreen } from './components/layout/SplashScreen'
import { SegmentationLab } from './components/segmentation/SegmentationLab'
import { MasterComparison } from './components/comparison/MasterComparison'
import { ThresholdingLab } from './components/thresholding/ThresholdingLab'
import { ApiError, api, imageSrc } from './services/api'
import type { CompareParams, CompareResponse, ImageAsset, SampleKind, ThresholdParams, ThresholdRunResponse } from './types/api'
import type { HistoryDraft, HistoryEntry, HistoryImageSnapshot } from './types/history'
import { useSessionHistory } from './hooks/useSessionHistory'

type View = 'lab' | 'comparison' | 'segmentation'
type Toast = { id: number; message: string; type: 'success' | 'error' | 'info' }
type ImageOrigin = { isSample: boolean; sourceFile: File | null; sampleKind?: SampleKind }

function viewFromHash(): View {
  const hash = window.location.hash.replace(/^#/, '')
  return hash === 'comparison' || hash === 'segmentation' ? hash : 'lab'
}

function cloneJson<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T
}

function fromDataUrl(value: string) {
  return value.includes(',') ? value.slice(value.indexOf(',') + 1) : value
}

function summarizeThreshold(result: ThresholdRunResponse) {
  const threshold = result.global?.meta.threshold
  const thresholds = result.global?.meta.thresholds
  let thresholdText = ''
  if (typeof threshold === 'number') thresholdText = `T=${threshold.toFixed(1)}`
  else if (Array.isArray(thresholds) && thresholds.length) {
    const values = thresholds.filter((item): item is number => typeof item === 'number')
    if (values.length) thresholdText = `T∈[${Math.min(...values).toFixed(0)}, ${Math.max(...values).toFixed(0)}]`
  }
  const times = [result.global?.ms, result.local?.ms].filter((value): value is number => typeof value === 'number')
  const time = times.length ? `${times.reduce((sum, value) => sum + value, 0).toFixed(1)}ms` : ''
  return [thresholdText, time].filter(Boolean).join(' · ') || `${result.method} · ${result.mode}`
}

function summarizeThresholdParams(params: ThresholdParams) {
  if (params.method === 'optimal') return `init=${params.init_mode}${params.init_mode === 'manual' ? ` ${params.init_value}` : ''} · tol=${params.tol} · iter=${params.max_iter}`
  if (params.method === 'otsu') return `bins=${params.bins}`
  if (params.method === 'spectral') return `k=${params.n_classes} · bins=${params.bins}/${params.local_bins} · ${params.output}`
  return `win=${params.window} · C=${params.C} · ${params.adaptive_method}`
}

function summarizeComparison(result: CompareResponse) {
  const agreements = result.custom_vs_library.map(row => row.agree).filter((value): value is number => typeof value === 'number')
  if (!agreements.length) return `${result.custom_vs_library.length} algorithm comparisons`
  const average = agreements.reduce((sum, value) => sum + value, 0) / agreements.length
  return `${result.custom_vs_library.length} algorithms · avg ${(average <= 1 ? average * 100 : average).toFixed(1)}% match`
}

function summarizeComparisonParams(params: Omit<CompareParams, 'image_id'>) {
  return `k=${params.n_classes} · win=${params.window} · repeats=${params.repeats}`
}

function draftFromEntry(entry: HistoryEntry): HistoryDraft {
  const { id: _id, pinned: _pinned, createdAt: _createdAt, updatedAt: _updatedAt, ...draft } = entry
  return draft
}

function latestForImage<T extends HistoryEntry['kind']>(entries: HistoryEntry[], kind: T, imageId: string) {
  return entries
    .filter((entry): entry is Extract<HistoryEntry, { kind: T }> => entry.kind === kind && entry.image.imageId === imageId)
    .sort((a, b) => b.updatedAt - a.updatedAt)[0]
}

export default function App() {
  const [view, setView] = useState<View>(viewFromHash)
  const [image, setImage] = useState<ImageAsset | null>(null)
  const imageRef = useRef<ImageAsset | null>(null)
  const imageOriginRef = useRef(new Map<string, ImageOrigin>())
  const imageSnapshotRef = useRef(new Map<string, HistoryImageSnapshot>())
  const thresholdControllerRef = useRef<AbortController | null>(null)
  const comparisonControllerRef = useRef<AbortController | null>(null)
  const [thresholdParams, setThresholdParams] = useState<ThresholdParams>({ ...thresholdDefaults, image_id: '' })
  const [comparisonParams, setComparisonParams] = useState<Omit<CompareParams, 'image_id'>>(comparisonDefaults)
  const [runResult, setRunResult] = useState<ThresholdRunResponse | null>(null)
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null)
  const [thresholdRunning, setThresholdRunning] = useState(false)
  const [comparisonRunning, setComparisonRunning] = useState(false)
  const [connected, setConnected] = useState(false)
  const [dark, setDark] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [showSplash, setShowSplash] = useState(true)
  const [restoreToken, setRestoreToken] = useState(0)
  const [activeThresholdId, setActiveThresholdId] = useState<string | null>(null)
  const [activeComparisonId, setActiveComparisonId] = useState<string | null>(null)
  const [toasts, setToasts] = useState<Toast[]>([])
  const toastIdRef = useRef(0)
  const history = useSessionHistory()

  const notify = useCallback((message: string, type: Toast['type'] = 'success') => {
    const id = ++toastIdRef.current
    setToasts(current => [...current.slice(-2), { id, message, type }])
    window.setTimeout(() => setToasts(current => current.filter(toast => toast.id !== id)), 3800)
  }, [])

  const snapshotForImage = useCallback((asset: ImageAsset): HistoryImageSnapshot => {
    const cached = imageSnapshotRef.current.get(asset.image_id)
    if (cached) return cached
    const origin = imageOriginRef.current.get(asset.image_id) ?? { isSample: false, sourceFile: null }
    const snapshot: HistoryImageSnapshot = {
      imageId: asset.image_id,
      filename: asset.filename,
      width: asset.width,
      height: asset.height,
      imageDataUrl: imageSrc(asset.image_base64),
      histogram: [...asset.histogram],
      isSample: origin.isSample,
      sourceFile: origin.sourceFile,
      sampleKind: origin.sampleKind,
    }
    imageSnapshotRef.current.set(asset.image_id, snapshot)
    return snapshot
  }, [])

  const abortRequests = useCallback(() => {
    thresholdControllerRef.current?.abort()
    comparisonControllerRef.current?.abort()
    thresholdControllerRef.current = null
    comparisonControllerRef.current = null
    setThresholdRunning(false)
    setComparisonRunning(false)
  }, [])

  const activateImage = useCallback((asset: ImageAsset, origin: ImageOrigin) => {
    abortRequests()
    imageOriginRef.current.set(asset.image_id, origin)
    imageSnapshotRef.current.delete(asset.image_id)
    imageRef.current = asset
    setImage(asset)
    setThresholdParams(current => ({ ...current, image_id: asset.image_id }))
    setRunResult(null)
    setActiveThresholdId(null)
    setActiveComparisonId(null)
    setView('lab')
  }, [abortRequests])

  const loadSample = useCallback(async (kind: SampleKind = 'thresholding') => {
    try {
      const asset = await api.sample(kind)
      setConnected(true)
      activateImage(asset, { isSample: true, sourceFile: null, sampleKind: kind })
      if (kind === 'segmentation') setView('segmentation')
      notify(kind === 'segmentation' ? 'Koi Garden sample loaded' : 'Nocturne sample loaded')
    } catch (error) {
      setConnected(false)
      notify(error instanceof Error ? error.message : 'Could not load the synthetic sample.', 'error')
    }
  }, [activateImage, notify])

  const uploadImage = useCallback(async (file: File) => {
    const asset = await api.upload(file)
    setConnected(true)
    activateImage(asset, { isSample: false, sourceFile: file })
    notify(`${asset.filename} loaded`)
  }, [activateImage, notify])

  useEffect(() => {
    const controller = new AbortController()
    const connect = async () => {
      try {
        await api.health(controller.signal)
        if (controller.signal.aborted) return
        setConnected(true)
        if (!imageRef.current) {
          const sample = await api.sample('thresholding', controller.signal)
          if (controller.signal.aborted) return
          imageOriginRef.current.set(sample.image_id, { isSample: true, sourceFile: null, sampleKind: 'thresholding' })
          imageSnapshotRef.current.delete(sample.image_id)
          imageRef.current = sample
          setImage(sample)
          setThresholdParams(current => ({ ...current, image_id: sample.image_id }))
        }
      } catch {
        if (!controller.signal.aborted) setConnected(false)
      }
    }
    void connect()
    return () => controller.abort()
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])

  useEffect(() => {
    const nextHash = `#${view}`
    if (window.location.hash !== nextHash) window.history.replaceState(null, '', nextHash)
  }, [view])

  useEffect(() => {
    setHistoryOpen(false)
    window.scrollTo(0, 0)
  }, [view])

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    const retainedImageIds = new Set(history.entries.map(entry => entry.image.imageId))
    if (image?.image_id) retainedImageIds.add(image.image_id)
    for (const imageId of imageSnapshotRef.current.keys()) {
      if (!retainedImageIds.has(imageId)) imageSnapshotRef.current.delete(imageId)
    }
    for (const imageId of imageOriginRef.current.keys()) {
      if (!retainedImageIds.has(imageId)) imageOriginRef.current.delete(imageId)
    }
  }, [history.entries, image?.image_id])

  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      if (historyOpen) setHistoryOpen(false)
      else if (uploadOpen) setUploadOpen(false)
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  }, [historyOpen, uploadOpen])

  const runThreshold = useCallback(async (requestedParams: ThresholdParams) => {
    const initialImage = imageRef.current
    if (!initialImage) return
    thresholdControllerRef.current?.abort()
    const controller = new AbortController()
    thresholdControllerRef.current = controller
    setThresholdRunning(true)
    let activeAsset = initialImage
    let params = { ...requestedParams, image_id: initialImage.image_id }
    try {
      let result: ThresholdRunResponse
      try {
        result = await api.run(params, controller.signal)
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 404 || controller.signal.aborted) throw error
        const origin = imageOriginRef.current.get(initialImage.image_id)
        if (!origin || (!origin.isSample && !origin.sourceFile)) throw error
        activeAsset = origin.sourceFile
          ? await api.upload(origin.sourceFile, controller.signal)
          : await api.sample(origin.sampleKind ?? 'thresholding', controller.signal)
        if (controller.signal.aborted || imageRef.current?.image_id !== initialImage.image_id) return
        imageOriginRef.current.set(activeAsset.image_id, origin)
        imageSnapshotRef.current.delete(activeAsset.image_id)
        imageRef.current = activeAsset
        setImage(activeAsset)
        params = { ...params, image_id: activeAsset.image_id }
        setThresholdParams(params)
        setRestoreToken(token => token + 1)
        result = await api.run(params, controller.signal)
      }
      if (controller.signal.aborted || imageRef.current?.image_id !== activeAsset.image_id) return
      setConnected(true)
      setRunResult(result)
      const savedParams = cloneJson({ ...params, method: result.method, mode: result.mode })
      const key = `${activeAsset.image_id}::${result.method}::${result.mode}`
      const draft: HistoryDraft = {
        kind: 'thresholding',
        coalesceKey: key,
        image: snapshotForImage(activeAsset),
        method: result.method,
        mode: result.mode,
        params: savedParams,
        result: cloneJson(result),
        previewDataUrl: imageSrc(result.local?.output_base64 ?? result.global?.output_base64 ?? activeAsset.image_base64),
        metricsSummary: summarizeThreshold(result),
        paramsSummary: summarizeThresholdParams(savedParams),
      }
      setActiveThresholdId(history.recordThresholding(draft as Extract<HistoryDraft, { kind: 'thresholding' }>))
    } catch (error) {
      if (!controller.signal.aborted) {
        if (error instanceof ApiError && error.status === 0) setConnected(false)
        notify(error instanceof Error ? error.message : 'Thresholding failed.', 'error')
      }
    } finally {
      if (thresholdControllerRef.current === controller) {
        thresholdControllerRef.current = null
        setThresholdRunning(false)
      }
    }
  }, [history.recordThresholding, notify, snapshotForImage])

  const runComparison = useCallback(async (requestedParams: CompareParams) => {
    const activeAsset = imageRef.current
    if (!activeAsset) return
    comparisonControllerRef.current?.abort()
    const controller = new AbortController()
    comparisonControllerRef.current = controller
    setComparisonRunning(true)
    const params: CompareParams = { ...requestedParams, image_id: activeAsset.image_id }
    const { image_id: _imageId, ...paramsWithoutImageId } = params
    setComparisonParams(paramsWithoutImageId)
    try {
      const result = await api.compare(params, controller.signal)
      if (controller.signal.aborted || imageRef.current?.image_id !== activeAsset.image_id) return
      setConnected(true)
      setCompareResult(result)
      const savedParams = cloneJson(params)
      const draft: HistoryDraft = {
        kind: 'comparison',
        coalesceKey: `${activeAsset.image_id}::comparison`,
        image: snapshotForImage(activeAsset),
        comparisonParams: savedParams,
        comparisonResult: cloneJson(result),
        previewDataUrl: imageSrc(result.global_vs_local[0]?.diff_base64 ?? activeAsset.image_base64),
        metricsSummary: summarizeComparison(result),
        paramsSummary: summarizeComparisonParams(savedParams),
      }
      setActiveComparisonId(history.recordComparison(draft as Extract<HistoryDraft, { kind: 'comparison' }>))
    } catch (error) {
      if (!controller.signal.aborted) {
        if (error instanceof ApiError && error.status === 0) setConnected(false)
        notify(error instanceof Error ? error.message : 'Comparison failed.', 'error')
      }
    } finally {
      if (comparisonControllerRef.current === controller) {
        comparisonControllerRef.current = null
        setComparisonRunning(false)
      }
    }
  }, [history.recordComparison, notify, snapshotForImage])

  const restoreEntry = useCallback((entry: HistoryEntry) => {
    abortRequests()
    const restoredImage: ImageAsset = {
      image_id: entry.image.imageId,
      filename: entry.image.filename,
      width: entry.image.width,
      height: entry.image.height,
      image_base64: fromDataUrl(entry.image.imageDataUrl),
      histogram: [...entry.image.histogram],
    }
    const origin = { isSample: entry.image.isSample, sourceFile: entry.image.sourceFile ?? null, sampleKind: entry.image.sampleKind }
    imageOriginRef.current.set(restoredImage.image_id, origin)
    imageSnapshotRef.current.set(restoredImage.image_id, entry.image)
    imageRef.current = restoredImage
    setImage(restoredImage)
    setHistoryOpen(false)

    if (entry.kind === 'thresholding') {
      setView('lab')
      setThresholdParams(cloneJson(entry.params))
      setRunResult(cloneJson(entry.result))
      setActiveThresholdId(entry.id)
      setRestoreToken(token => token + 1)
      const comparison = latestForImage(history.entries, 'comparison', entry.image.imageId)
      if (comparison) {
        setCompareResult(cloneJson(comparison.comparisonResult))
        setComparisonParams(cloneJson(comparison.comparisonParams))
        setActiveComparisonId(comparison.id)
      } else if (compareResult?.image_id !== entry.image.imageId) {
        setActiveComparisonId(null)
      }
      notify(`Restored ${entry.image.filename} · ${entry.method} (${entry.mode})`)
    } else {
      setView('comparison')
      setComparisonParams(cloneJson(entry.comparisonParams))
      setCompareResult(cloneJson(entry.comparisonResult))
      setActiveComparisonId(entry.id)
      const threshold = latestForImage(history.entries, 'thresholding', entry.image.imageId)
      if (threshold) {
        setThresholdParams(cloneJson(threshold.params))
        setRunResult(cloneJson(threshold.result))
        setActiveThresholdId(threshold.id)
        setRestoreToken(token => token + 1)
      } else {
        setRunResult(null)
        setActiveThresholdId(null)
        setThresholdParams(current => ({ ...current, image_id: entry.image.imageId }))
        setRestoreToken(token => token + 1)
      }
      notify(`Restored ${entry.image.filename} · Master Comparison`)
    }
  }, [abortRequests, compareResult?.image_id, history.entries, notify])

  const saveCurrentSnapshot = useCallback((kind: HistoryEntry['kind']) => {
    const activeId = kind === 'thresholding' ? activeThresholdId : activeComparisonId
    const entry = history.findEntry(activeId)
    if (!entry || entry.kind !== kind) {
      notify('Run the current settings before saving a snapshot.', 'info')
      return
    }
    const saved = history.saveSnapshot(draftFromEntry(entry), entry.id)
    if (saved.status === 'limit') notify('Pinned snapshot limit reached (25). Unpin an older snapshot to continue.', 'info')
    else if (saved.status === 'already-pinned') notify('This result is already pinned.', 'info')
    else notify('Snapshot pinned')
  }, [activeComparisonId, activeThresholdId, history, notify])

  const togglePin = useCallback((id: string) => {
    const status = history.togglePinned(id)
    if (status === 'limit') notify('Pinned snapshot limit reached (25).', 'info')
    else if (status === 'pinned') notify('Snapshot pinned')
    else if (status === 'unpinned') notify('Snapshot unpinned', 'info')
  }, [history, notify])

  const removeEntry = useCallback((id: string) => {
    history.remove(id)
    if (activeThresholdId === id) setActiveThresholdId(null)
    if (activeComparisonId === id) setActiveComparisonId(null)
  }, [activeComparisonId, activeThresholdId, history])

  const clearUnpinned = useCallback(() => {
    const removed = new Set(history.clearUnpinned())
    if (activeThresholdId && removed.has(activeThresholdId)) setActiveThresholdId(null)
    if (activeComparisonId && removed.has(activeComparisonId)) setActiveComparisonId(null)
    notify('Unpinned history cleared', 'info')
  }, [activeComparisonId, activeThresholdId, history, notify])

  const canSaveThreshold = Boolean(runResult && activeThresholdId && history.findEntry(activeThresholdId))
  const canSaveComparison = Boolean(compareResult && activeComparisonId && history.findEntry(activeComparisonId))

  const [dragging, setDragging] = useState(false)
  const onDrop = async (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files[0]
    if (file) {
      try { await uploadImage(file) } catch (error) { notify(error instanceof Error ? error.message : 'Upload failed.', 'error') }
    }
  }

  return <div className="app-shell" onDragStart={event => { if (event.target instanceof HTMLImageElement) event.preventDefault() }} onDragEnter={event => { if (event.dataTransfer.types.includes('Files')) setDragging(true) }} onDragOver={event => event.preventDefault()} onDragLeave={event => { if (event.currentTarget === event.target) setDragging(false) }} onDrop={event => void onDrop(event)}>
    {showSplash && <SplashScreen onDone={() => setShowSplash(false)}/>}
    <Header view={view} setView={setView} image={image} connected={connected} dark={dark} setDark={setDark} onUpload={() => setUploadOpen(true)} onSample={kind => void loadSample(kind)} onOpenHistory={() => setHistoryOpen(true)} historyCount={history.entries.length} historyOpen={historyOpen}/>
    {!connected && <BackendStatusBanner onReconnect={() => void loadSample()}/>}
    <div style={{ display: view === 'lab' ? 'block' : 'none' }}>
      <ThresholdingLab image={image} result={runResult} running={thresholdRunning} onRun={runThreshold} params={thresholdParams} onParamsChange={setThresholdParams} restoreToken={restoreToken} canSaveSnapshot={canSaveThreshold} onSaveSnapshot={() => saveCurrentSnapshot('thresholding')}/>
    </div>
    <div style={{ display: view === 'comparison' ? 'block' : 'none' }}>
      <MasterComparison image={image} result={compareResult} running={comparisonRunning} onRun={runComparison} onCancel={() => comparisonControllerRef.current?.abort()} comparisonParams={comparisonParams} onComparisonParamsChange={setComparisonParams} canSaveSnapshot={canSaveComparison} onSaveSnapshot={() => saveCurrentSnapshot('comparison')}/>
    </div>
    {view === 'segmentation' && <SegmentationLab image={image}/>}
    <ImageUploaderModal open={uploadOpen} onClose={() => setUploadOpen(false)} onUpload={uploadImage}/>
    <HistoryDrawer open={historyOpen} entries={history.entries} activeId={view === 'comparison' ? activeComparisonId : activeThresholdId} onClose={() => setHistoryOpen(false)} onRestore={restoreEntry} onTogglePin={togglePin} onDelete={removeEntry} onClearUnpinned={clearUnpinned}/>
    <div className="toast-stack" aria-live="polite">{toasts.map(toast => <div key={toast.id} className={`toast ${toast.type}`} role="status">{toast.type === 'success' ? <CheckCircle2 size={15}/> : toast.type === 'error' ? <TriangleAlert size={15}/> : <Info size={15}/>}<span>{toast.message}</span><button aria-label="Dismiss notification" onClick={() => setToasts(current => current.filter(item => item.id !== toast.id))}><X size={13}/></button></div>)}</div>
    {dragging && <div className="global-drop-overlay" onDragLeave={() => setDragging(false)}><div><span className="upload-icon">＋</span><b>Drop an image to load it</b><span>PNG, JPG, BMP, TIFF, or WebP · up to 20 MB</span></div></div>}
  </div>
}
