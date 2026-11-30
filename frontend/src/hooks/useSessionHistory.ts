import { useCallback, useRef, useState } from 'react'
import type { HistoryDraft, HistoryEntry } from '../types/history'

const MAX_UNPINNED = 15
const MAX_PINNED = 25

export type PinResult = 'pinned' | 'unpinned' | 'already-pinned' | 'limit' | 'missing' | 'created'

function createId() {
  return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
}

function orderAndLimit(entries: HistoryEntry[]) {
  const order = (a: HistoryEntry, b: HistoryEntry) => b.updatedAt - a.updatedAt || b.createdAt - a.createdAt
  const pinned = entries.filter(entry => entry.pinned).sort(order)
  const unpinned = entries.filter(entry => !entry.pinned).sort(order).slice(0, MAX_UNPINNED)
  return [...pinned, ...unpinned]
}

export function useSessionHistory() {
  const [entries, setEntries] = useState<HistoryEntry[]>([])
  const entriesRef = useRef<HistoryEntry[]>([])

  const commit = useCallback((next: HistoryEntry[]) => {
    entriesRef.current = next
    setEntries(next)
  }, [])

  const upsert = useCallback((draft: HistoryDraft) => {
    const current = entriesRef.current
    const existing = current.find(entry => !entry.pinned && entry.coalesceKey === draft.coalesceKey && entry.kind === draft.kind)
    const now = Date.now()
    const id = existing?.id ?? createId()
    const entry = {
      ...draft,
      id,
      pinned: false,
      createdAt: existing?.createdAt ?? now,
      updatedAt: now,
    } as HistoryEntry
    commit(orderAndLimit([entry, ...current.filter(item => item.id !== id)]))
    return id
  }, [commit])

  const recordThresholding = useCallback((draft: Extract<HistoryDraft, { kind: 'thresholding' }>) => upsert(draft), [upsert])
  const recordComparison = useCallback((draft: Extract<HistoryDraft, { kind: 'comparison' }>) => upsert(draft), [upsert])

  const setPinned = useCallback((id: string, pinned: boolean): PinResult => {
    const current = entriesRef.current
    const target = current.find(entry => entry.id === id)
    if (!target) return 'missing'
    if (target.pinned === pinned) return pinned ? 'already-pinned' : 'unpinned'
    if (pinned && current.filter(entry => entry.pinned).length >= MAX_PINNED) return 'limit'
    const next = current.map(entry => entry.id === id ? { ...entry, pinned, updatedAt: Date.now() } : entry)
    commit(orderAndLimit(next))
    return pinned ? 'pinned' : 'unpinned'
  }, [commit])

  const togglePinned = useCallback((id: string) => {
    const target = entriesRef.current.find(entry => entry.id === id)
    if (!target) return 'missing' as const
    return setPinned(id, !target.pinned)
  }, [setPinned])

  const saveSnapshot = useCallback((draft: HistoryDraft, activeId?: string | null) => {
    const current = entriesRef.current
    const active = activeId ? current.find(entry => entry.id === activeId) : undefined
    const matching = active?.kind === draft.kind && active.coalesceKey === draft.coalesceKey
      ? active
      : current.find(entry => !entry.pinned && entry.kind === draft.kind && entry.coalesceKey === draft.coalesceKey)

    if (matching?.pinned) return { status: 'already-pinned' as const, id: matching.id }
    if (matching) return { status: setPinned(matching.id, true), id: matching.id }
    if (current.filter(entry => entry.pinned).length >= MAX_PINNED) return { status: 'limit' as const, id: undefined }

    const now = Date.now()
    const entry = { ...draft, id: createId(), pinned: true, createdAt: now, updatedAt: now } as HistoryEntry
    commit(orderAndLimit([entry, ...current]))
    return { status: 'created' as const, id: entry.id }
  }, [commit, setPinned])

  const remove = useCallback((id: string) => {
    const current = entriesRef.current
    if (!current.some(entry => entry.id === id)) return false
    commit(current.filter(entry => entry.id !== id))
    return true
  }, [commit])

  const clearUnpinned = useCallback(() => {
    const current = entriesRef.current
    const removed = current.filter(entry => !entry.pinned).map(entry => entry.id)
    commit(current.filter(entry => entry.pinned))
    return removed
  }, [commit])

  const findEntry = useCallback((id?: string | null) => id ? entriesRef.current.find(entry => entry.id === id) : undefined, [])
  const pinnedCount = entries.filter(entry => entry.pinned).length
  const unpinnedCount = entries.length - pinnedCount

  return {
    entries,
    pinnedCount,
    unpinnedCount,
    recordThresholding,
    recordComparison,
    togglePinned,
    saveSnapshot,
    remove,
    clearUnpinned,
    findEntry,
  }
}
