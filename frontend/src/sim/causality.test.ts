import { describe, expect, it } from 'vitest'
import {
  parseCausality, parseTrial, splitLine, traceRows,
} from './causality'

const payload = {
  tick: 42, state: 'EVADING', mode: 'connectome_rate',
  brain_source: 'malecns', gf_cut: false,
  sensors: { odor_left: 0.2, odor_right: 0.4, vision_left: 0.1,
    vision_center: 0.25, vision_right: 0.05, looming: 0.7,
    taste_sweet: 0, taste_bitter: 0.3, feeding: 0 },
  channels_injected: { odor_left: 0.2, odor_right: 0.4 },
  pools: {
    orn_left: { mean: 0.31, count: 209 },
    orn_right: { mean: 0.35, count: 212 },
    lplc2: { mean: 0.42, count: 185 },
    lc4_left: { mean: 0.48, count: 71 },
    lc4_right: { mean: 0.45, count: 55 },
    dnp01: { mean: 0.52, count: 2 },
    dna_left: { mean: 0.01, count: 2 },
    dna_right: { mean: 0.005, count: 2 },
  },
  taste_pool: { mean: null, count: 0, label: 'none', route: 'interface' },
  components: {
    turn: { connectome: -0.02, interface_total: 0.18,
      connectome_share: 0.1, interface_share: 0.9 },
    escape: { connectome: 0.4, interface_total: 0.385,
      connectome_share: 0.51, interface_share: 0.49 },
    proboscis_extend: { connectome: 0, interface_total: -0.2,
      connectome_share: 0, interface_share: 1 },
  },
  commands_raw: { turn: 0.16, escape: 0.785 },
  commands: { turn: 0.12, thrust_signed: 0.3, escape: 0.7,
    proboscis_extend: 0 },
  honesty: 'interface dominates where share is high',
}

describe('causality trace parsing', () => {
  it('parses pools with counts and taste as no-pool', () => {
    const c = parseCausality(payload)!
    expect(c.pools.orn_left).toEqual({ mean: 0.31, count: 209 })
    expect(c.pools.dnp01.count).toBe(2)
    expect(c.taste_pool.mean).toBeNull()
    expect(c.taste_pool.count).toBe(0)
  })
  it('rows show sensor -> pool -> motor with interface share', () => {
    const rows = traceRows(parseCausality(payload)!)
    expect(rows.map(r => r.id)).toEqual(
      ['odor', 'looming', 'vision', 'taste'])
    expect(rows[0].poolLabel).toContain('ORN')
    expect(rows[1].poolLabel).toContain('LPLC2')
    expect(rows[1].poolLabel).toContain('DNp01')
    expect(rows[3].poolLabel).toContain('interface only')
    expect(splitLine(rows[0].split)).toContain('interface')
    expect(splitLine(rows[0].split)).toContain('90%')
  })
  it('rejects missing pools instead of inventing a trace', () => {
    expect(parseCausality({ tick: 1 })).toBeUndefined()
    expect(parseCausality(null)).toBeUndefined()
  })
})

describe('trial parsing', () => {
  it('parses measured failure with metrics', () => {
    const t = parseTrial({
      phase: 'failed', kind: 'threat', source: 'viewer', seed: null,
      target_pos: [20, 2, 20], elapsed_s: 3.2, timeout_s: 4,
      reason: 'threat expired with no escape response',
      metrics: { distance_m: 25.3, min_distance_m: 25.1,
        response_latency_ticks: null, gf_cut: false,
        peaks: { looming: 0, escape: 0 } },
      honesty: 'measured',
    })!
    expect(t.phase).toBe('failed')
    expect(t.metrics.response_latency_ticks).toBeNull()
    expect(t.reason).toContain('no escape')
  })
})
