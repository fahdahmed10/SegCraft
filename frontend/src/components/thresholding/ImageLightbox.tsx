import { useEffect, useState } from 'react'
import { Maximize2, X } from 'lucide-react'

export interface LightboxItem { src: string; title: string; pixelated?: boolean }
export function ImageLightbox({ item, onClose }: { item: LightboxItem | null; onClose: () => void }) {
  const [zoom, setZoom] = useState<'fit' | '1x' | '2x'>('fit'); const [pixelated, setPixelated] = useState(item?.pixelated ?? false); const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 })
  useEffect(() => { setZoom('fit'); setPixelated(item?.pixelated ?? false); setNaturalSize({ width: 0, height: 0 }) }, [item])
  useEffect(() => { if (!item) return; const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }; window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey) }, [item, onClose])
  if (!item) return null
  const zoomFactor = zoom === '2x' ? 2 : 1
  return <div className="lightbox" role="dialog" aria-modal="true" aria-label={`${item.title} image viewer`} onMouseDown={e => { if (e.target === e.currentTarget) onClose() }}>
    <header className="lightbox-head"><div><span className="eyebrow">IMAGE INSPECTOR</span><h2>{item.title}</h2></div><div className="lightbox-actions"><button className={`subtle-button ${zoom==='1x'?'selected':''}`} aria-pressed={zoom==='1x'} onClick={() => setZoom('1x')}>1×</button><button className={`subtle-button ${zoom==='2x'?'selected':''}`} aria-pressed={zoom==='2x'} onClick={() => setZoom('2x')}>2×</button><button className={`subtle-button ${zoom==='fit'?'selected':''}`} aria-pressed={zoom==='fit'} onClick={() => setZoom('fit')}><Maximize2 size={14}/> Fit</button><button className="subtle-button" onClick={() => setPixelated(!pixelated)}>{pixelated ? 'Smooth' : 'Pixelated'}</button><button className="icon-button" aria-label="Close image inspector" onClick={onClose}><X size={18}/></button></div></header>
    <div className="lightbox-stage"><img className="lightbox-image" src={item.src} alt={item.title} onLoad={e => setNaturalSize({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })} style={{ width: zoom==='fit' || !naturalSize.width ? 'auto' : `${naturalSize.width * zoomFactor}px`, maxWidth: zoom==='fit' ? '100%' : 'none', maxHeight: zoom==='fit' ? '100%' : 'none', imageRendering: pixelated ? 'pixelated' : 'auto' }}/></div>
  </div>
}
