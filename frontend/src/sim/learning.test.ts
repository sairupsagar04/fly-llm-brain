import { describe, expect, it } from 'vitest'
import { curvePoints, parseLearning } from './learning'

describe('learning payload', () => {
  it('parses weights/history and plots the curve', () => {
    const history = Array.from({ length: 10 }, (_, i) => ({
      trial: i + 1, cue: 'odor_a', rewarded: true,
      weight_before: i / 10, weight_after: (i + 1) / 10,
      weights: { odor_a: (i + 1) / 10, odor_b: 0 },
    }))
    const s = parseLearning({
      kind: 'modelled_rescorla_wagner_plasticity_not_biology',
      alpha: 0.25, lambda: 1,
      weights: { odor_a: 0.9, odor_b: 0 },
      learned_odor_bias: 0.162, bias_max: 0.18, history,
      honesty: 'modelled',
    })
    expect(s?.weights.odor_a).toBeCloseTo(0.9)
    expect(s?.history).toHaveLength(10)
    const pts = curvePoints(s!.history, 'odor_a')
    expect(pts.split(' ')).toHaveLength(10)
    // Rising curve: last point higher on screen (smaller y).
    const ys = pts.split(' ').map(p => Number(p.split(',')[1]))
    expect(ys[ys.length - 1]).toBeLessThan(ys[0])
  })

  it('rejects malformed payloads instead of inventing weights', () => {
    expect(parseLearning(null)).toBeUndefined()
    expect(parseLearning({ history: [] })).toBeUndefined()
  })
})
