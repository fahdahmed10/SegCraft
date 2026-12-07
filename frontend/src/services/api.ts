import type { CompareParams, CompareResponse, ImageAsset, SampleKind, SegmentationParams, SegmentationResponse, ThresholdParams, ThresholdRunResponse } from '../types/api'

const configuredBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '')
const apiUrl = (path: string) => configuredBase ? `${configuredBase}${path}` : path
export class ApiError extends Error { constructor(message: string, public status: number) { super(message); this.name = 'ApiError' } }
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response
  try { response = await fetch(apiUrl(path), init) } catch { throw new ApiError('Backend is unreachable. Start FastAPI and reconnect.', 0) }
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try { const body = await response.json() as { detail?: unknown }; if (typeof body.detail === 'string') message = body.detail } catch { /* keep status message */ }
    throw new ApiError(message, response.status)
  }
  return response.json() as Promise<T>
}
export const api = {
  health: (signal?: AbortSignal) => request<{ status: string }>('/health', { signal }),
  sample: (kind: SampleKind = 'thresholding', signal?: AbortSignal) => request<ImageAsset>(`/api/thresholding/sample?kind=${kind}`, { signal }),
  upload: (file: File, signal?: AbortSignal) => { const body = new FormData(); body.append('file', file); return request<ImageAsset>('/api/thresholding/upload', { method: 'POST', body, signal }) },
  run: (params: ThresholdParams, signal?: AbortSignal) => request<ThresholdRunResponse>('/api/thresholding/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params), signal }),
  compare: (params: CompareParams, signal?: AbortSignal) => request<CompareResponse>('/api/thresholding/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params), signal }),
  segment: (params: SegmentationParams, signal?: AbortSignal) => request<SegmentationResponse>('/api/segmentation/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params), signal }),
}
export const imageSrc = (base64: string) => `data:image/png;base64,${base64}`
