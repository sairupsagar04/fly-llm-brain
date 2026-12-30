import { describe, expect, it } from 'vitest'
import {
  VALIDATION_FALLBACK, experimentCsv, simValueForRow,
  type GfExperimentResult,
} from './experiment'
import { normalizePayload, parseHealth } from '../services/api'

const result: GfExperimentResult = {
  kind: 'giant_fiber_escape_experiment_modelled',
  brain_source: 'malecns', gf_neurons: ['10001', '10010'],
  mode: 'connectome_rate', tick_hz: 18, escape_threshold: 0.3,
  trials_per_cell: 1, protocol: 'test',
  summary: [{
    ramp_ticks: 2, approach: 'fast',
    gf_intact: { trials: 1, escape_probability: 1,
      latency_ticks_median: 1, latency_ticks_mean: 1,
      latency_ticks_sd: 0, latency_ticks_min: 1, latency_ticks_max: 1,
      latency_sim_ms_median: 55.6, peak_escape_connectome_mean: 0.4,
      peak_escape_interface_mean: 0.53 },
    gf_cut: { trials: 1, escape_probability: 1,
      latency_ticks_median: 3, latency_ticks_mean: 3,
      latency_ticks_sd: 0, latency_ticks_min: 3, latency_ticks_max: 3,
      latency_sim_ms_median: 166.7, peak_escape_connectome_mean: -0.17,
      peak_escape_interface_mean: 0.53 },
    delta: { latency_ticks_median_cut_minus_intact: 2,
      peak_escape_connectome_cut_minus_intact: -0.57,
      peak_escape_interface_cut_minus_intact: 0, note: 'x' },
  }],
  trials: [{
    ramp_ticks: 2, condition: 'gf_intact', seed: 1, looming_peak: 1,
    escaped: true, latency_ticks: 1, latency_sim_ms: 55.6,
    peak_escape: 0.94, peak_escape_connectome: 0.4,
    peak_escape_interface: 0.53, final_escape: 0.94,
    final_escape_connectome: 0.4, final_escape_interface: 0.53,
  }],
}

describe('giant fiber experiment frontend', () => {
  it('CSV has header + trial rows', () => {
    const csv = experimentCsv(result)
    expect(csv.split('\n')[0]).toContain('latency_ticks')
    expect(csv).toContain('gf_intact')
  })

  it('validation sim values are modelled-labelled', () => {
    for (const row of VALIDATION_FALLBACK) {
      const v = simValueForRow(row, result)
      expect(v.length).toBeGreaterThan(0)
      if (row.sim_key) expect(v).toContain('modelled')
    }
    expect(simValueForRow(VALIDATION_FALLBACK[0], null))
      .toContain('run the GF experiment')
  })

  it('payload parses gf_cut/experiment/proboscis', () => {
    const p = normalizePayload({
      tick: 1, fly: { pos: [0, 1, 0], vel: [0, 0, 0], rot: [0, 0, 0],
        wing_speed: 1 },
      sensory: {}, motor: {}, llm: { status: 'idle' },
      gf_cut: true, commands: { proboscis_extend: 0.61 },
      experiment: { status: 'done', result, error: null },
    })
    expect(p?.gfCut).toBe(true)
    expect(p?.proboscisExtend).toBeCloseTo(0.61)
    expect(p?.experiment?.status).toBe('done')
  })

  it('health parses validation/honesty', () => {
    const h = parseHealth({
      validation_panel: VALIDATION_FALLBACK,
      honesty: { title: 'What I made up', real: [], made_up: ['x'] },
    })
    expect(h.validation_panel?.length).toBe(VALIDATION_FALLBACK.length)
    expect(h.honesty?.title).toBe('What I made up')
  })
})
