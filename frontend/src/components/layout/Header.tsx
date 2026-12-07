import { useEffect, useRef, useState } from 'react'
import { Activity, BarChart3, ChevronDown, GitCompare, History as HistoryIcon, ImagePlus, Moon, ScanLine, Sun, Upload } from 'lucide-react'
import type { ImageAsset, SampleKind } from '../../types/api'
import { imageSrc } from '../../services/api'
type View = 'lab' | 'comparison' | 'segmentation'

export function Header({ view, setView, image, connected, dark, setDark, onUpload, onSample, onOpenHistory, historyCount, historyOpen }: { view: View; setView: (v: View) => void; image: ImageAsset | null; connected: boolean; dark: boolean; setDark: (v: boolean) => void; onUpload: () => void; onSample: (kind: SampleKind) => void; onOpenHistory: () => void; historyCount: number; historyOpen: boolean }) {
  const [sampleOpen, setSampleOpen] = useState(false)
  const sampleRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!sampleOpen) return
    const onPointerDown = (event: PointerEvent) => { if (!sampleRef.current?.contains(event.target as Node)) setSampleOpen(false) }
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') setSampleOpen(false) }
    window.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKeyDown)
    return () => { window.removeEventListener('pointerdown', onPointerDown); window.removeEventListener('keydown', onKeyDown) }
  }, [sampleOpen])
  const chooseSample = (kind: SampleKind) => { setSampleOpen(false); onSample(kind) }
  return <header className="topbar">
    <div className="brand"><div className="brand-mark"><img src="/favicon.png" alt="" width="40" height="40" decoding="async"/></div><div className="brand-name">SegCraft<span>VISION STUDIO</span></div></div>
    <nav className="main-nav" aria-label="Workspace modules">
      <button className={view === 'lab' ? 'active' : ''} onClick={() => setView('lab')}><BarChart3 size={13}/>Thresholding Lab</button>
      <button className={view === 'comparison' ? 'active' : ''} onClick={() => setView('comparison')}><GitCompare size={13}/>Master Comparison</button>
      <button className={view === 'segmentation' ? 'active' : ''} onClick={() => setView('segmentation')}><ScanLine size={13}/>Segmentation</button>
    </nav>
    <div className="header-image"><div className="thumbnail">{image?<img src={imageSrc(image.image_base64)} alt="Current image thumbnail"/>:<ImagePlus size={15}/>}</div><div className="header-image-info"><b title={image?.filename}>{image?.filename ?? 'No image loaded'}</b><span>{image ? `${image.width} × ${image.height} px` : 'Waiting for backend'}</span></div><button className="subtle-button" onClick={onUpload}><Upload size={14}/> Upload</button><div className={`sample-picker ${sampleOpen ? 'open' : ''}`} ref={sampleRef}><button className="sample-button" aria-haspopup="menu" aria-expanded={sampleOpen} aria-label="Choose a synthetic sample" onClick={() => setSampleOpen(value => !value)}>Sample<ChevronDown className="sample-chevron" size={12}/></button>{sampleOpen && <div className="sample-menu" role="menu" aria-label="Curated synthetic samples"><span className="sample-menu-eyebrow">Curated studies</span><button type="button" role="menuitem" onClick={() => chooseSample('thresholding')}><span className="sample-swatch sample-swatch-thresholding" aria-hidden="true"/><span className="sample-menu-copy"><b>Nocturne</b><small>Grayscale · global &amp; local thresholding</small></span></button><button type="button" role="menuitem" onClick={() => chooseSample('segmentation')}><span className="sample-swatch sample-swatch-segmentation" aria-hidden="true"/><span className="sample-menu-copy"><b>Koi Garden</b><small>Color · clustering &amp; region segmentation</small></span></button></div>}</div></div>
    <div className="header-right"><button className={`history-open-button ${historyOpen ? 'selected' : ''}`} onClick={onOpenHistory} aria-label={`Open session history, ${historyCount} entries`} aria-expanded={historyOpen}><HistoryIcon size={15}/><span>History</span><b className="history-open-count">{historyCount}</b></button><span className={`health-dot ${connected ? 'online' : 'offline'}`} title={connected ? 'Backend connected' : 'Backend offline'}><Activity size={14}/></span><button className="icon-button theme-toggle" aria-label="Toggle light and dark theme" title={dark ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setDark(!dark)}>{dark ? <Sun size={17}/> : <Moon size={17}/>}</button></div>
  </header>
}
