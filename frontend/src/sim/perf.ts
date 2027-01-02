/**
 * Frame-time statistics + perf export (2027-01-02).
 *
 * The DevMeter samples rAF frame times; this module turns a
 * sample window into fps/avg/p50/p95/p99/1%-low and a plain-text
 * export a viewer can paste into a bug report. Measured on the
 * viewer's device only -- no fps claim is made for other hardware.
 * Bundle budget is enforced at build time by
 * tools/check_bundle_budget.mjs (docs/perf-budget.md).
 */
export interface FrameStats {
  frames: number
  fps: number
  avgMs: number
  p50Ms: number
  p95Ms: number
  p99Ms: number
  /** Mean fps of the slowest 1% of frames. */
  low1Fps: number
  jankFrames: number
}

export function frameStats(frameMs: number[]): FrameStats | null {
  const clean = frameMs.filter(v => Number.isFinite(v) && v > 0 && v < 1000)
  if (clean.length < 2) return null
  const sorted = [...clean].sort((a, b) => a - b)
  const avg = clean.reduce((a, b) => a + b, 0) / clean.length
  const pct = (q: number) =>
    sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))]
  const slowCount = Math.max(1, Math.floor(sorted.length * 0.01))
  const slow = sorted.slice(-slowCount)
  const slowAvg = slow.reduce((a, b) => a + b, 0) / slow.length
  return {
    frames: clean.length,
    fps: 1000 / avg,
    avgMs: avg,
    p50Ms: pct(0.5),
    p95Ms: pct(0.95),
    p99Ms: pct(0.99),
    low1Fps: 1000 / slowAvg,
    jankFrames: clean.filter(v => v > 25).length,
  }
}

export function perfExportText(
  stats: FrameStats,
  context: {
    engineSource: string
    socialEnabled: boolean
    devicePixelRatio: number
    viewport: string
    userAgent: string
  },
): string {
  return [
    'Fly-LLM-Brain perf sample (measured on this device)',
    `fps ${stats.fps.toFixed(1)} · avg ${stats.avgMs.toFixed(2)}ms` +
      ` · p50 ${stats.p50Ms.toFixed(2)}ms` +
      ` · p95 ${stats.p95Ms.toFixed(2)}ms` +
      ` · p99 ${stats.p99Ms.toFixed(2)}ms` +
      ` · 1% low ${stats.low1Fps.toFixed(1)}fps` +
      ` · jank>25ms ${stats.jankFrames}/${stats.frames} frames`,
    `engine ${context.engineSource}` +
      ` · social(second fly) ${context.socialEnabled ? 'on' : 'off'}` +
      ` · dpr ${context.devicePixelRatio}` +
      ` · viewport ${context.viewport}`,
    `ua ${context.userAgent}`,
    'Note: rAF frame times on this device/browser only; ' +
      'not a claim for other hardware.',
  ].join('\n')
}
