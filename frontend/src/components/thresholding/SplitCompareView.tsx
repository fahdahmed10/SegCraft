import { useState } from 'react'
import { ArrowLeftRight } from 'lucide-react'
export function SplitCompareView({ left, right, leftLabel, rightLabel }: { left: string; right: string; leftLabel: string; rightLabel: string }) {
  const [split, setSplit] = useState(50)
  const [aspect, setAspect] = useState<number | null>(null)
  const measure = (image: HTMLImageElement) => {
    if (image.naturalWidth > 0 && image.naturalHeight > 0) {
      setAspect(image.naturalWidth / image.naturalHeight)
    }
  }
  return <div className="split-view" style={aspect ? { aspectRatio: String(aspect) } : undefined}>
    <img className="split-layer" src={left} alt={leftLabel} onLoad={event => measure(event.currentTarget)} />
    <img className="split-layer split-layer-overlay" src={right} alt={rightLabel} onLoad={event => measure(event.currentTarget)} style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }} />
    <div className="split-line" style={{ left: `${split}%` }}><span><ArrowLeftRight size={14}/></span></div>
    <input aria-label="Compare image wipe" type="range" min="5" max="95" value={split} onChange={e => setSplit(Number(e.target.value))}/>
    <span className="split-label left">{leftLabel}</span><span className="split-label right">{rightLabel}</span>
  </div>
}
