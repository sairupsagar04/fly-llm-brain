import { describe, expect, it } from 'vitest'
import {
  buildShareUrl, causalityGraph, decodeShareParams, formatPValue,
  neuronIdForWire, parseNeuronInspect, parseNullResults,
  parsePureConnectome, parseShuffleBench, pathwayGraph,
} from './lab'
import { parseCausality } from './causality'

describe('share-link seed+scenario encode/decode', () => {
  it('round-trips through URL params', () => {
    const url = buildShareUrl(
      'https://fly-llm-brain.vercel.app/?dev=1', 1234, 'conflict')
    expect(url).toContain('seed=1234')
    expect(url).toContain('scenario=conflict')
    expect(url).toContain('dev=1') // unrelated params preserved
    const decoded = decodeShareParams(new URL(url).search)
    expect(decoded.seed).toBe(1234)
    expect(decoded.scenario).toBe('conflict')
  })
  it('garbage params decode to null, challenge= alias accepted', () => {
    const garbage = decodeShareParams('?seed=abc&scenario=nope')
    expect(garbage.seed).toBeNull()
    expect(garbage.scenario).toBeNull()
    const alias = decodeShareParams('?challenge=chase&seed=7.9')
    expect(alias.seed).toBe(7)
    expect(alias.scenario).toBe('chase')
    expect(decodeShareParams('').seed).toBeNull()
  })
})

describe('defensive lab parsers (backend fields may be absent)', () => {
  it('pure_connectome flag', () => {
    expect(parsePureConnectome({ pure_connectome: true })).toBe(true)
    expect(parsePureConnectome({})).toBeUndefined()
    expect(parsePureConnectome({ pure_connectome: 'yes' })).toBeUndefined()
  })
  it('shuffle_bench nested real/shuffled records', () => {
    const b = parseShuffleBench({
      real: { escape_rate: 0.8, latency_ticks: 3 },
      shuffled: { escape_rate: 0.3, latency_ticks: 9 },
      trials: 40, note: 'same decoder, shuffled weights',
    })!
    expect(b.trials).toBe(40)
    expect(b.rows).toContainEqual(
      { label: 'escape_rate', real: 0.8, shuffled: 0.3, delta: 0.5 })
    expect(b.rows.find(r => r.label === 'latency_ticks')?.delta).toBe(-6)
  })
  it('shuffle_bench rows + flat shapes; absent/garbage -> undefined', () => {
    expect(parseShuffleBench({ rows: [
      { metric: 'forage', real: 0.6, shuffled: 0.2 }] })?.rows)
      .toEqual([{ label: 'forage', real: 0.6, shuffled: 0.2, delta: 0.4 }])
    expect(parseShuffleBench(
      { real_escape: 0.9, shuffled_escape: 0.1 })?.rows[0].label)
      .toBe('escape')
    expect(parseShuffleBench(undefined)).toBeUndefined()
    expect(parseShuffleBench({ real: {}, shuffled: {} })).toBeUndefined()
    expect(parseShuffleBench('nope')).toBeUndefined()
  })
  it('neuron_inspect with object + string links', () => {
    const n = parseNeuronInspect({
      id: 720575940, type: 'LPLC2', activity: 0.42, silenced: false,
      inputs: [{ id: '111', label: 'LC4', weight: 12, transmitter: 'ACh' }],
      outputs: ['222'],
    })!
    expect(n.id).toBe('720575940')
    expect(n.type).toBe('LPLC2')
    expect(n.inputs[0]).toMatchObject({ id: '111', weight: 12 })
    expect(n.outputs[0].id).toBe('222')
    expect(parseNeuronInspect({})).toBeUndefined()
    expect(parseNeuronInspect(null)).toBeUndefined()
  })
  it('wire ids: numeric neuron ids as numbers, pools as strings', () => {
    expect(neuronIdForWire('720575940')).toBe(720575940)
    expect(neuronIdForWire('lplc2')).toBe('lplc2')
  })
})

const causality = parseCausality({
  tick: 9, state: 'EVADING', mode: 'connectome_rate',
  brain_source: 'MaleCNS', gf_cut: false,
  sensors: { looming: 0.9, odor_left: 0.1, odor_right: 0.1 },
  channels_injected: {},
  pools: {
    lplc2: { mean: 0.7, count: 12 }, dnp01: { mean: 0.5, count: 2 },
    orn_left: { mean: 0.1, count: 30 }, orn_right: { mean: 0.1, count: 30 },
  },
  taste_pool: { mean: null, count: 0, label: '', route: '' },
  components: {}, commands_raw: {},
  commands: { escape: 0.8, turn: 0.05, thrust_signed: 0.2,
              proboscis_extend: 0 },
  honesty: '',
})!

describe('live neuron graph model', () => {
  it('causality graph: sensory->pool->motor, strongest chain highlighted', () => {
    const g = causalityGraph(causality)
    const cols = Object.fromEntries(g.nodes.map(n => [n.id, n.column]))
    expect(cols['sensor:looming']).toBe('sensory')
    expect(cols['lplc2']).toBe('pool')
    expect(cols['motor:escape']).toBe('motor')
    const lit = g.edges.filter(e => e.highlighted)
      .map(e => `${e.pre}→${e.post}`)
    expect(lit).toEqual(['sensor:looming→lplc2', 'lplc2→dnp01',
                         'dnp01→motor:escape'])
    expect(g.nodes.find(n => n.id === 'lplc2'))
      .toMatchObject({ count: 12, silenceable: true })
    expect(g.highlightLabel).toContain('looming')
  })
  it('pathway graph highlights the top motor chain only', () => {
    const g = pathwayGraph({
      nodes: [
        { id: 'a', role: 'sensory', label: 'a', activation: 0.5 },
        { id: 'b', role: 'interneuron', label: 'b', activation: 0.4 },
        { id: 'c', role: 'motor', label: 'c', activation: 0.3 },
        { id: 'd', role: 'interneuron', label: 'd', activation: 0.1 },
      ],
      edges: [
        { pre: 'a', post: 'b', weight: 1, sign: 1, contribution: 0.5 },
        { pre: 'b', post: 'c', weight: 1, sign: 1, contribution: 0.4 },
        { pre: 'a', post: 'd', weight: 1, sign: -1, contribution: 0.1 },
      ],
      top_motor_chain: ['a', 'b', 'c'],
    })
    expect(g.edges.filter(e => e.highlighted)).toHaveLength(2)
    expect(g.nodes.find(n => n.id === 'b')?.column).toBe('pool')
  })
})

describe('share-link v2 (brain/mode/engine/pure/shuffle/data hash)', () => {
  it('round-trips the full replay state', () => {
    const url = buildShareUrl('https://example.app/?dev=1', 99, 'chase', {
      brain: 'malecns', mode: 'connectome_rate', engine: 'worker',
      pure: true, shuffleSeed: 42, dataHash: '1e441c479e35',
      version: 'fly-llm-brain@1.0.0',
    })
    const d = decodeShareParams(new URL(url).search)
    expect(d).toEqual({
      seed: 99, scenario: 'chase', brain: 'malecns',
      mode: 'connectome_rate', engine: 'worker', pure: true,
      shuffleSeed: 42, dataHash: '1e441c479e35',
      version: 'fly-llm-brain@1.0.0',
    })
    expect(url).toContain('dev=1')
  })
  it('garbage engine/pure/data decode to null', () => {
    const d = decodeShareParams(
      '?engine=nope&pure=maybe&data=xyz&shuffle=abc')
    expect(d.engine).toBeNull()
    expect(d.pure).toBeNull()
    expect(d.dataHash).toBeNull()
    expect(d.shuffleSeed).toBeNull()
  })
})

describe('null results parser (negative results first-class)', () => {
  it('parses rows with effect/p/n/verdict', () => {
    const v = parseNullResults({
      generated: '2026-12-31', note: 'internal control',
      results: [
        { label: 'odor turn topology', effect: -0.02, p_value: 0.42,
          n: 20, verdict: 'null — not topology-carried' },
        { metric: 'vision avoid', delta: 0.31, p: 0.0004, trials: 20 },
      ],
    })!
    expect(v.rows).toHaveLength(2)
    expect(v.rows[0].pValue).toBe(0.42)
    expect(v.rows[0].verdict).toContain('null')
    expect(v.rows[1].effect).toBe(0.31)
    expect(formatPValue(0.0004)).toBe('4.0e-4')
    expect(formatPValue(null)).toBe('—')
  })
  it('absent/garbage/empty -> undefined (panel says not published)', () => {
    expect(parseNullResults(null)).toBeUndefined()
    expect(parseNullResults('<html>spa fallback</html>')).toBeUndefined()
    expect(parseNullResults({ results: [] })).toBeUndefined()
    expect(parseNullResults({ results: [{ effect: 1 }] }))
      .toBeUndefined()
  })
})
