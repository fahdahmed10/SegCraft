import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { ArrowLeftRight } from 'lucide-react'

export function SplitCompareView({ left, right, leftLabel, rightLabel }: { left: string; right: string; leftLabel: string; rightLabel: string }) {
  const [split, setSplit] = useState(50)
  const [aspect, setAspect] = useState<number | null>(null)
  const viewRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const leftRef = useRef<HTMLImageElement>(null)
  const rightRef = useRef<HTMLImageElement>(null)

  const measure = (image: HTMLImageElement) => {
    if (image.naturalWidth > 0 && image.naturalHeight > 0) {
      setAspect(image.naturalWidth / image.naturalHeight)
    }
  }

  useEffect(() => {
    for (const image of [leftRef.current, rightRef.current]) {
      if (image?.complete) measure(image)
    }
  }, [left, right])

  const updateFromClientX = (clientX: number) => {
    const rect = viewRef.current?.getBoundingClientRect()
    if (!rect || rect.width === 0) return
    setSplit(Math.min(95, Math.max(5, ((clientX - rect.left) / rect.width) * 100)))
  }

  const startDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'mouse' && event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    inputRef.current?.focus({ preventScroll: true })
    updateFromClientX(event.clientX)
  }

  const drag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) updateFromClientX(event.clientX)
  }

  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }

  return <div
    ref={viewRef}
    className="split-view"
    style={{ aspectRatio: aspect ? String(aspect) : '4 / 3' }}
    onPointerDown={startDrag}
    onPointerMove={drag}
    onPointerUp={endDrag}
    onPointerCancel={endDrag}
    onDoubleClick={() => setSplit(50)}
    onDragStart={event => event.preventDefault()}
  >
    <img ref={leftRef} className="split-layer" src={left} alt={leftLabel} draggable={false} onLoad={event => measure(event.currentTarget)} />
    <img ref={rightRef} className="split-layer split-layer-overlay" src={right} alt={rightLabel} draggable={false} onLoad={event => measure(event.currentTarget)} style={{ clipPath: `inset(0 0 0 ${split}%)` }} />
    <div className="split-line" style={{ left: `${split}%` }}><span><ArrowLeftRight size={14}/></span></div>
    <input ref={inputRef} aria-label="Compare image wipe" type="range" min="5" max="95" value={split} onChange={e => setSplit(Number(e.target.value))}/>
    <span className="split-label left">{leftLabel}</span><span className="split-label right">{rightLabel}</span>
  </div>
}
