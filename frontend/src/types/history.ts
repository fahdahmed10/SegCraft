import type {
  CompareParams,
  CompareResponse,
  Method,
  RunMode,
  SampleKind,
  ThresholdParams,
  ThresholdRunResponse,
} from './api'

export type ThresholdMethod = Method
export type ThresholdMode = RunMode
export type HistoryFilter = 'all' | 'lab' | 'benchmarks' | 'pinned'

export interface HistoryImageSnapshot {
  imageId: string
  filename: string
  width: number
  height: number
  imageDataUrl: string
  histogram: number[]
  isSample: boolean
  sourceFile?: File | null
  sampleKind?: SampleKind
}

interface HistoryEntryBase {
  id: string
  coalesceKey: string
  pinned: boolean
  createdAt: number
  updatedAt: number
  image: HistoryImageSnapshot
  previewDataUrl: string
  metricsSummary: string
  paramsSummary: string
}

export interface ThresholdingHistoryEntry extends HistoryEntryBase {
  kind: 'thresholding'
  method: ThresholdMethod
  mode: ThresholdMode
  params: ThresholdParams
  result: ThresholdRunResponse
}

export interface ComparisonHistoryEntry extends HistoryEntryBase {
  kind: 'comparison'
  comparisonParams: CompareParams
  comparisonResult: CompareResponse
}

export type HistoryEntry = ThresholdingHistoryEntry | ComparisonHistoryEntry
export type ThresholdingHistoryDraft = Omit<ThresholdingHistoryEntry, 'id' | 'pinned' | 'createdAt' | 'updatedAt'>
export type ComparisonHistoryDraft = Omit<ComparisonHistoryEntry, 'id' | 'pinned' | 'createdAt' | 'updatedAt'>
export type HistoryDraft = ThresholdingHistoryDraft | ComparisonHistoryDraft
