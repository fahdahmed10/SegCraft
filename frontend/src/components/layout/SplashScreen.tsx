import { useCallback, useEffect, useRef, useState } from 'react'

type Phase = 'gathering' | 'formed' | 'sliding' | 'leaving'

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
const easeOutCubic = (value: number) => 1 - Math.pow(1 - value, 3)

export function SplashScreen({ onDone }: { onDone: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [phase, setPhase] = useState<Phase>('gathering')
  const [reduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const doneRef = useRef(false)
  const onDoneRef = useRef(onDone)
  onDoneRef.current = onDone

  const close = useCallback(() => {
    if (doneRef.current) return
    doneRef.current = true
    onDoneRef.current()
  }, [])

  const skip = useCallback(() => {
    setPhase('leaving')
    window.setTimeout(close, 450)
  }, [close])

  useEffect(() => {
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    const timers: number[] = []
    const after = (delay: number, action: () => void) => {
      timers.push(window.setTimeout(action, delay))
    }
    let frame = 0
    let cancelled = false

    if (reduced) {
      setPhase('sliding')
      after(1200, () => setPhase('leaving'))
      after(1700, close)
    } else {
      const logo = new Image()
      logo.decoding = 'async'
      logo.onload = () => {
        if (cancelled) return
        const canvas = canvasRef.current
        const context = canvas?.getContext('2d')
        if (!canvas || !context) return

        const size = 640
        canvas.width = size
        canvas.height = size

        const sample = document.createElement('canvas')
        sample.width = 128
        sample.height = 128
        const sampleContext = sample.getContext('2d', { willReadFrequently: true })
        if (!sampleContext) return
        sampleContext.drawImage(logo, 0, 0, 128, 128)
        const pixels = sampleContext.getImageData(0, 0, 128, 128).data
        const targets: Array<{ x: number; y: number }> = []
        for (let y = 2; y < 128; y += 5) {
          for (let x = 2; x < 128; x += 5) {
            if (pixels[(y * 128 + x) * 4 + 3] > 70) {
              targets.push({ x: (x / 128) * size, y: (y / 128) * size })
            }
          }
        }
        if (!targets.length) return

        const colors = ['#fcf7f4', '#fcf7f4', '#fcf7f4', '#ffd8cc', '#ff8a65', '#dc2f02']
        const particles = targets.map(target => {
          const angle = Math.random() * Math.PI * 2
          const distance = size * (0.34 + Math.random() * 0.38)
          return {
            startX: size / 2 + Math.cos(angle) * distance,
            startY: size / 2 + Math.sin(angle) * distance,
            targetX: target.x + (Math.random() - 0.5) * 3,
            targetY: target.y + (Math.random() - 0.5) * 3,
            radius: 3.3 + Math.random() * 2.8,
            delay: Math.random() * 220,
            swirl: (Math.random() - 0.5) * 90,
            color: colors[Math.floor(Math.random() * colors.length)],
            brightness: 0.55 + Math.random() * 0.45,
          }
        })

        const started = performance.now()
        const gatherMs = 1150
        const draw = (now: number) => {
          if (cancelled) return
          const elapsed = now - started
          context.clearRect(0, 0, size, size)
          for (const particle of particles) {
            const progress = clamp((elapsed - particle.delay) / gatherMs, 0, 1)
            const eased = easeOutCubic(progress)
            const arc = Math.sin(eased * Math.PI)
            const x = particle.startX + (particle.targetX - particle.startX) * eased + particle.swirl * arc
            const y = particle.startY + (particle.targetY - particle.startY) * eased - Math.abs(particle.swirl) * 0.3 * arc
            context.globalAlpha = Math.min(1, progress * 8) * particle.brightness
            context.fillStyle = particle.color
            context.beginPath()
            context.arc(x, y, particle.radius, 0, Math.PI * 2)
            context.fill()
          }
          context.globalAlpha = 1
          if (elapsed < gatherMs + 600) frame = window.requestAnimationFrame(draw)
        }
        frame = window.requestAnimationFrame(draw)
      }
      logo.src = '/logo-mark-light.png'

      after(1280, () => setPhase('formed'))
      after(1480, () => setPhase('sliding'))
      after(2940, () => setPhase('leaving'))
      after(3490, close)
    }

    return () => {
      cancelled = true
      window.cancelAnimationFrame(frame)
      timers.forEach(timer => window.clearTimeout(timer))
      document.body.style.overflow = previousOverflow
    }
  }, [close, reduced])

  return <section className={`splash-screen ${phase}${reduced ? ' reduced' : ''}`} aria-label="SegCraft intro" onClick={skip}>
    <div className="splash-aura" aria-hidden="true"/>
    <div className="splash-lockup">
      <div className="splash-mark">
        <canvas ref={canvasRef} className="splash-canvas" aria-hidden="true"/>
        <img className="splash-logo" src="/logo-mark-light.png" alt=""/>
      </div>
      <div className="splash-word"><span>SegCraft</span></div>
    </div>
    <button className="splash-skip" type="button" onClick={event => { event.stopPropagation(); skip() }}>Skip intro</button>
  </section>
}
