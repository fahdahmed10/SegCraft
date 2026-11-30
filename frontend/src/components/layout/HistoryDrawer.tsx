import { useEffect, useMemo, useState } from 'react'
import { Bookmark, Clock3, Pin, PinOff, Trash2, X } from 'lucide-react'
import type { HistoryEntry, HistoryFilter } from '../../types/history'

interface HistoryDrawerProps {
  open: boolean
  entries: HistoryEntry[]
  activeId?: string | null
  onClose: () => void
  onRestore: (entry: HistoryEntry) => void
  onTogglePin: (id: string) => void
  onDelete: (id: string) => void
  onClearUnpinned: () => void
}

const filters: { id: HistoryFilter; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'lab', label: 'Lab' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'pinned', label: 'Pinned' },
]

function relativeTime(timestamp: number, now: number) {
  const seconds = Math.max(0, Math.floor((now - timestamp) / 1000))
  if (seconds < 60) return 'Just now'
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  return `${days}d ago`
}

function methodLabel(method: string) {
  return method.charAt(0).toUpperCase() + method.slice(1)
}

export function HistoryDrawer({ open, entries, activeId, onClose, onRestore, onTogglePin, onDelete, onClearUnpinned }: HistoryDrawerProps) {
  const [filter, setFilter] = useState<HistoryFilter>('all')
  const [now, setNow] = useState(Date.now())

  useEffect(() => {
    if (!open) return
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    const timer = window.setInterval(() => setNow(Date.now()), 30000)
    return () => {
      document.body.style.overflow = previousOverflow
      window.clearInterval(timer)
    }
  }, [open])

  const counts = useMemo(() => ({
    all: entries.length,
    lab: entries.filter(entry => entry.kind === 'thresholding').length,
    benchmarks: entries.filter(entry => entry.kind === 'comparison').length,
    pinned: entries.filter(entry => entry.pinned).length,
  }), [entries])

  const visibleEntries = useMemo(() => entries.filter(entry => {
    if (filter === 'lab') return entry.kind === 'thresholding'
    if (filter === 'benchmarks') return entry.kind === 'comparison'
    if (filter === 'pinned') return entry.pinned
    return true
  }), [entries, filter])

  return <div className={`history-drawer-backdrop ${open ? 'open' : ''}`} aria-hidden={!open} onMouseDown={event => { if (event.currentTarget === event.target) onClose() }}>
    <aside className="history-drawer" role="dialog" aria-modal={open} aria-labelledby="history-drawer-title" aria-hidden={!open}>
      <header className="history-drawer-header">
        <div>
          <span className="eyebrow">WORKSPACE MEMORY</span>
          <h2 id="history-drawer-title">Session History <span className="history-count">{entries.length}</span></h2>
        </div>
        <div className="history-header-actions">
          <button className="history-clear-button" disabled={!entries.some(entry => !entry.pinned)} onClick={onClearUnpinned}>Clear Unpinned</button>
          <button className="icon-button" aria-label="Close history drawer" onClick={onClose}><X size={17}/></button>
        </div>
      </header>

      <div className="history-filter-tabs" role="tablist" aria-label="Filter session history">
        {filters.map(item => <button key={item.id} role="tab" aria-selected={filter === item.id} className={filter === item.id ? 'selected' : ''} onClick={() => setFilter(item.id)}>
          {item.label}<span>{counts[item.id]}</span>
        </button>)}
      </div>

      <div className="history-entry-list">
        {visibleEntries.map(entry => <article key={entry.id} className={`history-entry ${entry.pinned ? 'is-pinned' : ''}`}>
          <button className={`history-entry-main ${activeId === entry.id ? 'is-active' : ''}`} onClick={() => onRestore(entry)} title={`Restore ${entry.image.filename}`}>
            <div className="history-entry-heading">
              <span className="history-filename" title={entry.image.filename}>{entry.image.filename}</span>
              <span className="history-time"><Clock3 size={11}/>{relativeTime(entry.updatedAt, now)}</span>
            </div>
            <div className="history-badges">
              <span className={`history-kind ${entry.kind}`}>{entry.kind === 'comparison' ? 'Comparison' : methodLabel(entry.method)}</span>
              {entry.kind === 'thresholding' && <span className="history-mode">{methodLabel(entry.mode)}</span>}
              {entry.pinned && <span className="history-pinned-badge"><Pin size={10}/>Pinned</span>}
              <span className="history-dimensions">{entry.image.width} × {entry.image.height}</span>
            </div>
            <div className="history-previews">
              <div className="history-preview-frame"><span>Original</span><img src={entry.image.imageDataUrl} alt={`${entry.image.filename} original preview`}/></div>
              <span className="history-preview-arrow" aria-hidden="true">→</span>
              <div className="history-preview-frame"><span>{entry.kind === 'comparison' ? 'Difference' : 'Output'}</span><img src={entry.previewDataUrl} alt={`${entry.image.filename} result preview`}/></div>
            </div>
            <div className="history-metrics">{entry.metricsSummary}</div>
            <div className="history-params">{entry.paramsSummary}</div>
          </button>
          <div className="history-entry-actions">
            <button className="icon-button" aria-label={entry.pinned ? `Unpin ${entry.image.filename}` : `Pin ${entry.image.filename}`} title={entry.pinned ? 'Unpin snapshot' : 'Pin snapshot'} onClick={() => onTogglePin(entry.id)}>
              {entry.pinned ? <PinOff size={14}/> : <Pin size={14}/>}
            </button>
            <button className="icon-button history-delete-button" aria-label={`Delete ${entry.image.filename} history entry`} title="Delete history entry" onClick={() => onDelete(entry.id)}><Trash2 size={14}/></button>
          </div>
        </article>)}
        {visibleEntries.length === 0 && <div className="history-empty-state">
          <span><Bookmark size={19}/></span>
          <b>{filter === 'pinned' ? 'No pinned snapshots yet' : 'No session history yet'}</b>
          <p>{filter === 'pinned' ? 'Use Save Snapshot or pin a card to keep a result here.' : 'Run a thresholding method or comparison to create a history entry.'}</p>
        </div>}
      </div>
      <footer className="history-drawer-footer"><span><span className="history-dot"/>Stored in this session’s memory</span><span>{entries.filter(entry => !entry.pinned).length}/15 working entries</span></footer>
    </aside>
  </div>
}
