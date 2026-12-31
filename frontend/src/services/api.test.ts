import { describe, expect, it } from 'vitest'
import { normalizePayload, parseHealth, pickServerTimeMs } from './api'

const baseTick = {
  tick: 42,
  fly: { pos: [1, 2, 3], vel: [0, 0, -1], rot: [0.1, 0.5, -0.05], wing_speed: 1.1 },
  sensory: { vision_left: 0.1, looming: 0.2, odor: 0.4 },
  motor: { thrust: 0.5 },
  llm: { status: 'idle' },
  state: 'CRUISING',
  mode: 'connectome_rate',
}

describe('normalizePayload Phase 0/1 fields (defensive)', () => {
  it('older backend without seq/timestamp/decoder still parses', () => {
    const p = normalizePayload(baseTick)!
    expect(p.tick).toBe(42)
    expect(p.seq).toBeUndefined()
    expect(p.serverTimeMs).toBeUndefined()
    expect(p.decoder).toBeUndefined()
  })

  it('reads seq + server timestamp + decoder when present', () => {
    const p = normalizePayload({
      ...baseTick, seq: 1042, server_time_ms: 1_700_000_000_123,
      decoder: { alpha: 0.35, deadband: 0.02, label: 'x' },
    })!
    expect(p.seq).toBe(1042)
    expect(p.serverTimeMs).toBe(1_700_000_000_123)
    expect(p.decoder).toEqual({ alpha: 0.35, deadband: 0.02 })
  })

  it('accepts alias field names and epoch-seconds timestamps', () => {
    expect(pickServerTimeMs({ timestamp: 1_700_000_000 })).toBe(1_700_000_000_000)
    expect(pickServerTimeMs({ ts_ms: 55_000 })).toBe(55_000)
    expect(pickServerTimeMs({})).toBeUndefined()
    const p = normalizePayload({ ...baseTick, sequence: 7 })!
    expect(p.seq).toBe(7)
  })

  it('reads backend server_time OBJECT (monotonic_s) -- teleport regression', () => {
    // Live backend shape; numeric-only parsing returned undefined
    // and bursty receive-time spacing teleported the visual fly.
    const p = normalizePayload({ ...baseTick,
      server_time: { wall_unix: 1_798_644_434.6, monotonic_s: 432_845.046 } })!
    expect(p.serverTimeMs).toBeCloseTo(432_845_046, 0)
    expect(pickServerTimeMs({ server_time: { wall_unix: 1_700_000_000 } }))
      .toBe(1_700_000_000_000)
  })

  it('rejects malformed ticks', () => {
    expect(normalizePayload(null)).toBeNull()
    expect(normalizePayload({ tick: 'x' })).toBeNull()
  })
})

describe('parseHealth Phase 0 fields (defensive)', () => {
  it('older health payload: new fields null/empty, nothing crashes', () => {
    const h = parseHealth({
      llm_status: 'connected',
      connectome: { source_label: 'FlyWire', neurons: 1447, edges: 23324 },
      ollama: { available: true, model: 'qwen2.5-coder:3b' },
    })
    expect(h.tick_ms).toBeNull()
    expect(h.decoder).toBeNull()
    expect(h.ollama.host).toBeNull()
    expect(h.warnings).toEqual([])
  })

  it('new health payload: tick_ms, decoder, host, mode, warnings', () => {
    const h = parseHealth({
      llm_status: 'connected', mode: 'connectome_rate', tick_hz: 18,
      tick_ms: 1.34,
      decoder: { lowpass_alpha: 0.3, deadband: 0.015 },
      ollama: { available: true, model: 'qwen2.5-coder:3b', host: 'http://localhost:11434' },
      warnings: ['9 unreachable motor neurons', 42],
    })
    expect(h.tick_ms).toBeCloseTo(1.34)
    expect(h.tick_hz).toBe(18)
    expect(h.mode).toBe('connectome_rate')
    expect(h.decoder).toEqual({ lowpass_alpha: 0.3, deadband: 0.015 })
    expect(h.ollama.host).toBe('http://localhost:11434')
    expect(h.warnings).toEqual(['9 unreachable motor neurons'])
  })

  it('hosted health payload: inferway provider parsed honestly', () => {
    const h = parseHealth({
      llm_status: 'connectome-only', llm_provider: 'inferway',
      llm: { provider: 'inferway', available: false,
             model: 'qwen/qwen4-35b-a3b-uncensored',
             host: 'https://api.inferway.ai/v1' },
      ollama: { available: false, model: null, host: null },
    })
    expect(h.llm_provider).toBe('inferway')
    expect(h.llm?.available).toBe(false)
    expect(h.ollama.available).toBe(false)
    expect(h.ollama.model).toBe('qwen/qwen4-35b-a3b-uncensored')
  })

  it('garbage health payload degrades to connectome-only defaults', () => {
    const h = parseHealth(undefined)
    expect(h.llm_status).toBe('connectome-only')
    expect(h.ollama.available).toBe(false)
  })
})

describe('normalizePayload Fix 1 contract (defensive)', () => {
  it('parses counts, events, calibration, command components, threat', () => {
    const p = normalizePayload({
      ...baseTick,
      decoder_calibration: { escape_gain: 15, turn: { left: 8, right: 8.5 }, label: 'x' },
      command_components: { escape: 0.42, turn_left: -0.1 },
      events: [
        { tick: 41, text: 'placed food @ (1.0, 2.0)' },
        'backend note',
        { message: 't=40 | already prefixed' },
        { nope: true }, 42,
      ],
      world: {
        obstacles: [{ id: 1, kind: 'rock', pos: [0, 0, 0], radius: 0.5, height: 0.5 },
                    { kind: 'ufo', pos: [1, 0, 1] }, { pos: 'bad' }],
        foods: [{ id: 2, pos: [1, 0.3, 2] }],
        threat: [4, 2.4, -3], light_on: true,
        counts: { foods: 1, obstacles: 2 },
      },
    })!
    expect(p.decoderCalibration).toEqual({ escape_gain: 15, turn_left: 8, turn_right: 8.5 })
    expect(p.commandComponents).toEqual({ escape: 0.42, turn_left: -0.1 })
    expect(p.events).toEqual([
      { tick: 41, text: 't=41 | placed food @ (1.0, 2.0)' },
      { tick: 42, text: 'backend note' },
      { tick: 42, text: 't=40 | already prefixed' },
    ])
    expect(p.world!.threat).toEqual([4, 2.4, -3])
    expect(p.world!.counts).toEqual({ foods: 1, obstacles: 2 })
    expect(p.world!.obstacles).toHaveLength(2) // malformed entry filtered
    expect(p.world!.obstacles[1].kind).toBe('rock') // unknown kind → rock
  })

  it('older backend without Fix 1 fields: all optional, nothing crashes', () => {
    const p = normalizePayload(baseTick)!
    expect(p.decoderCalibration).toBeUndefined()
    expect(p.commandComponents).toBeUndefined()
    expect(p.events).toBeUndefined()
    expect(p.world).toBeUndefined()
  })

  it('nested alias shapes for calibration / components / counts', () => {
    const p = normalizePayload({
      ...baseTick,
      decoder: { alpha: 0.3, calibration: { escape_gain: 12 } },
      command: { components: { thrust: 0.7 } },
      counts: { food_count: 3, obstacle_count: 9 },
      world: { obstacles: [], foods: [], threat: null, light_on: false },
    })!
    expect(p.decoderCalibration).toEqual({ escape_gain: 12 })
    expect(p.commandComponents).toEqual({ thrust: 0.7 })
    expect(p.world!.counts).toEqual({ foods: 3, obstacles: 9 })
    expect(p.world!.threat).toBeNull()
    expect(p.world!.light_on).toBe(false)
  })
})

describe('normalizePayload LLM truth fields', () => {
  it('preserves request_id/kind/pending_since/grounding + event seq', () => {
    const p = normalizePayload({
      ...baseTick,
      llm: {
        status: 'pending', request_id: 9, kind: 'explain',
        pending_since_ms: 1_700_000_000_000,
        grounding: { validated: true, rejected_numbers: [42], snapshot_tick: 40 },
      },
      events: [{ tick: 41, seq: 1041, text: 'backend note' }],
    })!
    expect(p.llm.status).toBe('pending')
    expect(p.llm.request_id).toBe(9)
    expect(p.llm.kind).toBe('explain')
    expect(p.llm.pending_since_ms).toBe(1_700_000_000_000)
    expect(p.llm.grounding).toEqual(
      { validated: true, rejected_numbers: ['42'], snapshot_tick: 40 })
    expect(p.events).toEqual(
      [{ tick: 41, seq: 1041, text: 't=41 | backend note' }])
  })
})

describe('Connectome Lab contract (defensive)', () => {
  it('parses pure_connectome + shuffle_bench + neuron_inspect from tick', () => {
    const p = normalizePayload({
      ...baseTick, pure_connectome: true,
      shuffle_bench: { real: { escape_rate: 0.8 },
                       shuffled: { escape_rate: 0.3 }, trials: 20 },
      neuron_inspect: { id: 'lplc2', type: 'LPLC2', activity: 0.5,
                        inputs: [{ id: 'a', weight: 3 }], outputs: ['b'] },
    })!
    expect(p.pureConnectome).toBe(true)
    expect(p.shuffleBench?.rows[0]).toEqual(
      { label: 'escape_rate', real: 0.8, shuffled: 0.3, delta: 0.5 })
    expect(p.neuronInspect?.type).toBe('LPLC2')
    expect(p.neuronInspect?.outputs[0].id).toBe('b')
  })
  it('absent lab fields stay undefined; health carries shuffle_bench', () => {
    const p = normalizePayload(baseTick)!
    expect(p.pureConnectome).toBeUndefined()
    expect(p.shuffleBench).toBeUndefined()
    expect(p.neuronInspect).toBeUndefined()
    const h = parseHealth({ shuffle_bench: { rows: [
      { metric: 'forage', real: 0.6, shuffled: 0.2 }] },
      pure_connectome: false })
    expect(h.shuffle_bench?.rows[0].delta).toBeCloseTo(0.4)
    expect(h.pure_connectome).toBe(false)
    expect(parseHealth({}).shuffle_bench).toBeNull()
  })
})
