import { Activity, BarChart3, GitCompare, History as HistoryIcon, ImagePlus, Moon, ScanLine, Sun, Upload } from 'lucide-react'
import type { ImageAsset } from '../../types/api'
import { imageSrc } from '../../services/api'
type View = 'lab' | 'comparison' | 'segmentation'

export function Header({ view, setView, image, connected, dark, setDark, onUpload, onSample, onOpenHistory, historyCount, historyOpen }: { view: View; setView: (v: View) => void; image: ImageAsset | null; connected: boolean; dark: boolean; setDark: (v: boolean) => void; onUpload: () => void; onSample: () => void; onOpenHistory: () => void; historyCount: number; historyOpen: boolean }) {
  return <header className="topbar">
    <div className="brand"><div className="brand-mark"><img src="/favicon.png" alt="" width="40" height="40" decoding="async"/></div><div className="brand-name">SegCraft<span>VISION STUDIO</span></div></div>
    <nav className="main-nav" aria-label="Workspace modules">
      <button className={view === 'lab' ? 'active' : ''} onClick={() => setView('lab')}><BarChart3 size={13}/>Thresholding Lab</button>
      <button className={view === 'comparison' ? 'active' : ''} onClick={() => setView('comparison')}><GitCompare size={13}/>Master Comparison</button>
      <button className={view === 'segmentation' ? 'active' : ''} onClick={() => setView('segmentation')}><ScanLine size={13}/>Segmentation</button>
    </nav>
    <div className="header-image"><div className="thumbnail">{image?<img src={imageSrc(image.image_base64)} alt="Current image thumbnail"/>:<ImagePlus size={15}/>}</div><div className="header-image-info"><b title={image?.filename}>{image?.filename ?? 'No image loaded'}</b><span>{image ? `${image.width} × ${image.height} px` : 'Waiting for backend'}</span></div><button className="subtle-button" onClick={onUpload}><Upload size={14}/> Upload</button><button className="sample-button" onClick={onSample}>Sample</button></div>
    <div className="header-right"><button className={`history-open-button ${historyOpen ? 'selected' : ''}`} onClick={onOpenHistory} aria-label={`Open session history, ${historyCount} entries`} aria-expanded={historyOpen}><HistoryIcon size={15}/><span>History</span><b className="history-open-count">{historyCount}</b></button><span className={`health-dot ${connected ? 'online' : 'offline'}`} title={connected ? 'Backend connected' : 'Backend offline'}><Activity size={14}/></span><button className="icon-button theme-toggle" aria-label="Toggle light and dark theme" title={dark ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setDark(!dark)}>{dark ? <Sun size={17}/> : <Moon size={17}/>}</button></div>
  </header>
}
