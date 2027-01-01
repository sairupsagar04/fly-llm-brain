import { describe, expect, it } from 'vitest'
import { buildDecisionStory } from './decisionStory'
import { IDLE_TRIAL, parseCausality, parseTrial } from './causality'

const causality = parseCausality({
  tick: 42, state: 'EVADING', mode: 'connectome_rate',
  brain_source: 'malecns', gf_cut: false,
  sensors: { looming: 0.7 }, channels_injected: {},
  pools: { dnp01: { mean: 0.52, count: 2 } },
  taste_pool: { mean: null, count: 0, label: 'x', route: 'y' },
  components: {
    turn: { connectome: -0.02, interface_total: 0.18,
      connectome_share: 0.1, interface_share: 0.9 },
    escape: { connectome: 0.4, interface_total: 0.385,
      connectome_share: 0.51, interface_share: 0.49 },
  },
  commands_raw: {}, commands: {}, honesty: '',
})!

const trial = parseTrial({
  phase: 'success', kind: 'threat', source: 'random', seed: 7,
  target_pos: [1, 2, 3], elapsed_s: 1.2, timeout_s: 12,
  reason: 'escaped', honesty: '',
  metrics: {
    response_latency_ticks: 1, min_distance_m: 2.5,
    displacement_m: 3.1, gf_cut: false, contact: false,
    peaks: { escape: 0.89, escape_connectome: 0.45,
      escape_interface: 0.44, turn_abs: 0.3,
      turn_connectome_abs: 0.1, turn_interface_abs: 0.2 },
  },
})!

describe('decision story export', () => {
  it('carries seed, outcome, latency, shares and honesty footer', () => {
    const s = buildDecisionStory({
      trial, causality, engineSource: 'worker',
      pureConnectome: false, gfCut: false, shuffleSeed: null,
      url: 'https://example.test/?seed=7',
    })
    expect(s).toContain('seed 7')
    expect(s).toContain('SUCCESS')
    expect(s).toContain('response latency 1 ticks')
    expect(s).toContain('not biological ms')
    expect(s).toContain('Escape: connectome 51%')
    expect(s).toContain('interface term 49%')
    expect(s).toContain('7,998 of ~165k neurons')
    expect(s).toContain('connectome does not steer alone')
    expect(s).toContain('Odor steering is interface-carried')
    expect(s).toContain('https://example.test/?seed=7')
  })

  it('pure + cut + shuffle are stated, never hidden', () => {
    const s = buildDecisionStory({
      trial, causality, engineSource: 'backend',
      pureConnectome: true, gfCut: true, shuffleSeed: 3,
    })
    expect(s).toContain('PURE connectome')
    expect(s).toContain('DNp01 giant fiber CUT')
    expect(s).toContain('shuffled-wiring control, seed 3')
  })

  it('idle trial and missing trace claim no numbers', () => {
    const s = buildDecisionStory({
      trial: IDLE_TRIAL, causality: null, engineSource: 'reflex',
      pureConnectome: false, gfCut: false, shuffleSeed: null,
    })
    expect(s).toContain('none run yet')
    expect(s).toContain('NOT the connectome')
    expect(s).toContain('no pool numbers are claimed')
    expect(s).not.toContain('Peak commands')
  })
})
