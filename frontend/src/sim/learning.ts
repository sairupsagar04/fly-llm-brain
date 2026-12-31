/** Odor->food associative learning readout.
 * Backend (flybrain/learning.py) owns the Rescorla-Wagner weights
 * and trial history; the frontend only parses and plots them.
 * Modelled plasticity — not mushroom-body learning, not connectome. */

export interface LearningTrial {
  trial: number; cue: string; rewarded: boolean
  weight_before: number; weight_after: number
  weights: Record<string, number>
}
export interface LearningState {
  kind: string; alpha: number; lambda: number
  weights: Record<string, number>
  learned_odor_bias: number; bias_max: number
  history: LearningTrial[]; honesty: string
}
export const IDLE_LEARNING: LearningState = {
  kind: 'modelled_rescorla_wagner_plasticity_not_biology',
  alpha: 0.25, lambda: 1, weights: { odor_a: 0, odor_b: 0 },
  learned_odor_bias: 0, bias_max: 0.18, history: [], honesty: '',
}

const num = (x: unknown, d = 0): number =>
  (typeof x === 'number' && Number.isFinite(x) ? x : d)
const str = (x: unknown): string => (typeof x === 'string' ? x : '')

export function parseLearning(v: unknown): LearningState | undefined {
  if (!v || typeof v !== 'object') return undefined
  const c = v as Record<string, any>
  if (!c.weights || typeof c.weights !== 'object') return undefined
  const weights: Record<string, number> = {}
  for (const [k, val] of Object.entries(c.weights)) weights[k] = num(val)
  const history: LearningTrial[] = Array.isArray(c.history)
    ? c.history.filter((r: any) => r && typeof r === 'object').map((r: any) => ({
        trial: num(r.trial), cue: str(r.cue), rewarded: !!r.rewarded,
        weight_before: num(r.weight_before),
        weight_after: num(r.weight_after),
        weights: Object.fromEntries(
          Object.entries(r.weights ?? {}).map(([k, val]) => [k, num(val)])),
      }))
    : []
  return {
    kind: str(c.kind), alpha: num(c.alpha, 0.25), lambda: num(c.lambda, 1),
    weights, learned_odor_bias: num(c.learned_odor_bias),
    bias_max: num(c.bias_max, 0.18), history, honesty: str(c.honesty),
  }
}

/** SVG polyline points for one cue's weight over trials (0..1 y). */
export function curvePoints(
  history: LearningTrial[], cue: string, w = 248, h = 64, pad = 6,
): string {
  if (history.length < 2) return ''
  return history.map((r, i) => {
    const x = pad + (i / (history.length - 1)) * (w - pad * 2)
    const y = h - pad - Math.max(0, Math.min(1, r.weights[cue] ?? 0)) *
      (h - pad * 2)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}
