import { useEffect, useRef, useState } from 'react'
import { useSimStore, visualPoseRef } from '../../store/useSimStore'
import { frameStats, perfExportText } from '../../sim/perf'

/**
 * Dev meter: fps + frame time + interpolation state.
 * Toggle with the FPS button in the tactical strip, the ` key, or
 * ?dev=1 / ?fps=1. Values are written straight to the DOM at 4 Hz —
 * no React re-render per frame, tabular numerals so digits never
 * jitter the plate width. Instant show/hide (keyboard toggle =
 * no animation, per motion rules).
 *
 * 2027-01-02: p50/p99/1%-low via sim/perf + Copy perf sample
 * export (measured on this device only; no cross-device claim).
 */
export default function DevMeter() {
  const show = useSimStore(s => s.showDevMeter)
  const tickMs = useSimStore(s => s.health?.tick_ms ?? null)
  const tickHz = useSimStore(s => s.health?.tick_hz ?? null)
  const connection = useSimStore(s => s.connection)
  const ref = useRef<HTMLDivElement>(null)
  const framesRef = useRef<number[]>([])
  const backendRef = useRef({ tickMs, tickHz, connection })
  backendRef.current = { tickMs, tickHz, connection }
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!show) return
    let raf = 0
    let last = performance.now()
    let lastPaint = 0
    const frames: number[] = []
    framesRef.current = frames
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop)
      const dt = now - last
      last = now
      if (dt > 0 && dt < 1000) {
        frames.push(dt)
        if (frames.length > 600) frames.shift()
      }
      if (now - lastPaint < 250 || !ref.current) return
      const stats = frameStats(frames.slice(-120))
      if (!stats) return
      lastPaint = now
      const v = visualPoseRef
      const b = backendRef.current
      const tickLine = b.tickMs !== null
        ? `tick ${b.tickMs.toFixed(1)}ms${b.tickHz ? ` @${b.tickHz}Hz` : ''}`
        : `link ${b.connection}`
      ref.current.textContent =
        `${stats.fps.toFixed(0).padStart(3)} FPS  ${stats.avgMs.toFixed(1)}ms avg  ` +
        `${stats.p95Ms.toFixed(1)}ms p95  ${stats.low1Fps.toFixed(0)} 1%low\n` +
        `pose ${v.mode}  buf ${v.bufferDepth}  age ${Math.round(v.tickAgeMs)}ms` +
        `${v.seq !== null ? `  seq ${v.seq}` : ''}\n${tickLine}`
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [show])

  if (!show) return null
  const copyPerf = async () => {
    const stats = frameStats(framesRef.current)
    if (!stats) return
    const s = useSimStore.getState()
    const text = perfExportText(stats, {
      engineSource: s.engineSource,
      socialEnabled: s.socialEnabled,
      devicePixelRatio: window.devicePixelRatio,
      viewport: `${window.innerWidth}x${window.innerHeight}`,
      userAgent: navigator.userAgent,
    })
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
    } catch {
      setCopied(false)
    }
  }
  return (
    <div className="plate dev-meter" role="status" aria-label="Performance meter">
      <span className="dev-meter-tag">DEV</span>
      <div ref={ref} className="dev-meter-body">— FPS</div>
      <button type="button" className="dev-meter-copy" onClick={copyPerf}>
        {copied ? 'Copied' : 'Copy perf sample'}
      </button>
    </div>
  )
}
