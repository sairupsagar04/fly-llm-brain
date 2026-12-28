import { useEffect, useRef } from 'react'
import { useSimStore, visualPoseRef } from '../../store/useSimStore'

/**
 * Phase 0 dev meter: fps + frame time + interpolation state.
 * Toggle with the FPS button in the tactical strip, the ` key, or
 * ?dev=1 / ?fps=1. Values are written straight to the DOM at 4 Hz —
 * no React re-render per frame, tabular numerals so digits never
 * jitter the plate width. Instant show/hide (keyboard toggle =
 * no animation, per motion rules).
 */
export default function DevMeter() {
  const show = useSimStore(s => s.showDevMeter)
  const tickMs = useSimStore(s => s.health?.tick_ms ?? null)
  const tickHz = useSimStore(s => s.health?.tick_hz ?? null)
  const connection = useSimStore(s => s.connection)
  const ref = useRef<HTMLDivElement>(null)
  const backendRef = useRef({ tickMs, tickHz, connection })
  backendRef.current = { tickMs, tickHz, connection }

  useEffect(() => {
    if (!show) return
    let raf = 0
    let last = performance.now()
    let lastPaint = 0
    const frames: number[] = []
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop)
      const dt = now - last
      last = now
      if (dt > 0 && dt < 1000) {
        frames.push(dt)
        if (frames.length > 120) frames.shift()
      }
      if (now - lastPaint < 250 || !ref.current || frames.length < 2) return
      lastPaint = now
      const sorted = [...frames].sort((a, b) => a - b)
      const avg = frames.reduce((a, b) => a + b, 0) / frames.length
      const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]
      const fps = 1000 / avg
      const v = visualPoseRef
      const b = backendRef.current
      const tickLine = b.tickMs !== null
        ? `tick ${b.tickMs.toFixed(1)}ms${b.tickHz ? ` @${b.tickHz}Hz` : ''}`
        : `link ${b.connection}`
      ref.current.textContent =
        `${fps.toFixed(0).padStart(3)} FPS  ${avg.toFixed(1)}ms avg  ${p95.toFixed(1)}ms p95\n` +
        `pose ${v.mode}  buf ${v.bufferDepth}  age ${Math.round(v.tickAgeMs)}ms` +
        `${v.seq !== null ? `  seq ${v.seq}` : ''}\n${tickLine}`
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [show])

  if (!show) return null
  return (
    <div className="plate dev-meter" role="status" aria-label="Performance meter">
      <span className="dev-meter-tag">DEV</span>
      <div ref={ref} className="dev-meter-body">— FPS</div>
    </div>
  )
}
