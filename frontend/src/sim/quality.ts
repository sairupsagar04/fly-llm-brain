/**
 * Adaptive DPR quality tiers with hysteresis + cooldown (team review:
 * a naive fps threshold oscillates at the boundary and downshifts on
 * GC spikes). Downshift only after sustained low fps, upshift only
 * after longer sustained headroom, and never more than one tier
 * change per cooldown window.
 */
export const DPR_TIERS = [1, 1.25, 1.5] as const
export interface QualityState {
  tier: number // index into DPR_TIERS
  lowSinceMs: number | null
  highSinceMs: number | null
  lastChangeMs: number
}
export const initialQuality = (nowMs = 0): QualityState => ({
  tier: DPR_TIERS.length - 1, lowSinceMs: null, highSinceMs: null,
  lastChangeMs: nowMs,
})
export const LOW_FPS = 50, HIGH_FPS = 58
export const LOW_SUSTAIN_MS = 2000, HIGH_SUSTAIN_MS = 5000, COOLDOWN_MS = 3000

export function nextQuality(
  q: QualityState, fps: number, nowMs: number,
): QualityState {
  const low = fps < LOW_FPS, high = fps > HIGH_FPS
  const lowSinceMs = low ? (q.lowSinceMs ?? nowMs) : null
  const highSinceMs = high ? (q.highSinceMs ?? nowMs) : null
  const cooled = nowMs - q.lastChangeMs >= COOLDOWN_MS
  if (cooled && low && lowSinceMs !== null &&
      nowMs - lowSinceMs >= LOW_SUSTAIN_MS && q.tier > 0) {
    return { tier: q.tier - 1, lowSinceMs: null, highSinceMs: null, lastChangeMs: nowMs }
  }
  if (cooled && high && highSinceMs !== null &&
      nowMs - highSinceMs >= HIGH_SUSTAIN_MS && q.tier < DPR_TIERS.length - 1) {
    return { tier: q.tier + 1, lowSinceMs: null, highSinceMs: null, lastChangeMs: nowMs }
  }
  if (lowSinceMs === q.lowSinceMs && highSinceMs === q.highSinceMs) return q
  return { ...q, lowSinceMs, highSinceMs }
}
