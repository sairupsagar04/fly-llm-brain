import { describe, it, expect } from 'vitest'
import {
  castVisionRays, createSim, evolveGeneration, initialPopulation, mutate,
  mulberry32, odorAt, policyForward, runEpisode, seedGenome, sense, stepSim,
  terrainHeight, GENOME_LEN, type Env, type Obstacle,
} from './engine'
import { normalizePayload } from '../services/api'

const rock = (x: number, z: number): Obstacle =>
  ({ id: 1, kind: 'rock', pos: [x, terrainHeight(x, z), z], radius: 0.8, height: 2.4 })
const env = (patch: Partial<Env> = {}): Env =>
  ({ obstacles: [], foods: [], threat: null, lightOn: true, ...patch })
const foodEnv = env({ foods: [{ id: 1, pos: [-2.6, terrainHeight(-2.6, -4.6) + 0.32, -4.6] }] })

describe('terrain & sensing', () => {
  it('terrain is flat-ish at centre, hilly outside, always finite', () => {
    expect(Math.abs(terrainHeight(0, 0))).toBeLessThan(0.05)
    expect(Number.isFinite(terrainHeight(30, -25))).toBe(true)
    expect(Math.abs(terrainHeight(24, 18))).toBeGreaterThan(0.1)
  })
  it('7 vision rays: obstacle ahead hits centre ray, clear elsewhere', () => {
    const rays = castVisionRays([0, 1.4, 0], 0, [rock(0, -2.5)])
    expect(rays).toHaveLength(7)
    expect(rays[3]).toBeGreaterThan(1.2)
    expect(rays[3]).toBeLessThan(2.2)
    expect(rays[0]).toBe(Infinity)
    const s = sense([0, 1.4, 0], 0, env({ obstacles: [rock(0, -2.5)] }))
    expect(s.vision_center).toBeGreaterThan(0.4)
  })
  it('obstacle on the right raises vision_right only', () => {
    const s = sense([0, 1.4, 0], 0, env({ obstacles: [rock(1.6, -1.6)] }))
    expect(s.vision_right).toBeGreaterThan(s.vision_left + 0.15)
  })
  it('bilateral odor: food on left smells stronger on left antenna', () => {
    const e = env({ foods: [{ id: 1, pos: [-1.2, 1.2, -0.6] }] })
    const s = sense([0, 1.4, 0], 0, e)
    expect(s.odor_left).toBeGreaterThan(s.odor_right)
    expect(s.odor).toBeGreaterThan(0.25)
  })
  it('odor falls off with distance and stretches downwind', () => {
    const foods = [{ id: 1, pos: [0, 0.3, 0] as [number, number, number] }]
    expect(odorAt([0.5, 0.6, 0], foods)).toBeGreaterThan(odorAt([4, 0.6, 0], foods))
    // wind blows +x: downwind point smells more than equal-distance upwind
    expect(odorAt([2.2, 0.6, 0.9], foods)).toBeGreaterThan(odorAt([-2.2, 0.6, -0.9], foods))
  })
})

describe('policy & evolution', () => {
  it('policy forward returns bounded outputs', () => {
    const s = sense([0, 1.4, 0], 0, foodEnv)
    const out = policyForward(seedGenome(7), s)
    expect(Math.abs(out.turn)).toBeLessThanOrEqual(1)
    expect(out.thrust).toBeGreaterThanOrEqual(0)
    expect(out.thrust).toBeLessThanOrEqual(1)
    expect(seedGenome(7)).toHaveLength(GENOME_LEN)
  })
  it('mutation changes some weights, keeps length', () => {
    const g = seedGenome(7)
    const m = mutate(g, mulberry32(3), 0.5, 0.4)
    expect(m).toHaveLength(GENOME_LEN)
    expect([...m].some((v, i) => v !== g[i])).toBe(true)
  })
  it('headless episode: seeded genome forages and lands on food', () => {
    const r = runEpisode(seedGenome(7), foodEnv, 123, 30)
    expect(r.landed).toBe(true)
    expect(r.fitness).toBeGreaterThan(5) // +10 landing dominates
  })
  it('evolution keeps elites: best fitness never regresses vs population best', () => {
    const pop = initialPopulation(12, 7)
    const before = Math.max(...pop.map((g, i) => runEpisode(g, foodEnv, 100 * 131 + i * 17 + 5).fitness))
    const gen = evolveGeneration(pop, foodEnv, 100)
    expect(gen.population).toHaveLength(12)
    expect(gen.bestFitness).toBeCloseTo(before, 5)
    expect(gen.successRate).toBeGreaterThan(0)
  })
  it('two generations run and produce finite fitness', () => {
    let pop = initialPopulation(12, 7)
    for (let g = 0; g < 2; g++) {
      const r = evolveGeneration(pop, foodEnv, 200 + g)
      pop = r.population
      expect(Number.isFinite(r.bestFitness)).toBe(true)
      expect(Number.isFinite(r.meanFitness)).toBe(true)
    }
  })
})

describe('behaviour state machine', () => {
  it('looming threat → EVADING with escape thrust away', () => {
    const st = createSim(5, [0, 1.6, 0])
    st.heading = 0
    stepSim(st, env({ threat: [0, 1.8, -1.6] }), seedGenome(7), 1 / 60)
    expect(st.state).toBe('EVADING')
    expect(st.motor.escape).toBeGreaterThan(0.4)
  })
  it('close obstacle → AVOIDING and banks away', () => {
    const st = createSim(5, [0, 1.4, 0])
    st.heading = 0
    stepSim(st, env({ obstacles: [rock(0.7, -1.3)] }), seedGenome(7), 1 / 60)
    expect(st.state).toBe('AVOIDING')
    expect(st.motor.left_turn).toBeGreaterThan(st.motor.right_turn)
  })
  it('odor present → FORAGING; empty meadow → CRUISING', () => {
    const st = createSim(5, [0, 1.5, -1])
    st.heading = 0
    stepSim(st, foodEnv, seedGenome(7), 1 / 60)
    expect(st.state).toBe('FORAGING')
    const st2 = createSim(5, [0, 1.8, 6])
    stepSim(st2, env(), seedGenome(7), 1 / 60)
    expect(st2.state).toBe('CRUISING')
  })
  it('collision costs −5 and pushes the fly out', () => {
    const st = createSim(5, [0, 1.2, 0])
    st.heading = 0
    const before = st.reward
    stepSim(st, env({ obstacles: [rock(0, -0.4)] }), seedGenome(7), 1 / 60)
    expect(st.collisions).toBe(1)
    expect(st.reward).toBeLessThan(before - 4)
  })
  it('landing on food gives +10 and LANDED state, then takeoff', () => {
    const st = createSim(5, [-2.6, terrainHeight(-2.6, -4.6) + 0.62, -4.35])
    st.heading = Math.PI
    for (let i = 0; i < 240 && !st.landed; i++) stepSim(st, foodEnv, seedGenome(7), 1 / 60)
    expect(st.landed).toBe(true)
    expect(st.state).toBe('LANDED')
    expect(st.reward).toBeGreaterThan(8)
    for (let i = 0; i < 60 * 4 && st.landed; i++) stepSim(st, foodEnv, seedGenome(7), 1 / 60)
    expect(st.landed).toBe(false)
  })
  it('fly stays in the open world (soft bound, no walls)', () => {
    const st = createSim(9, [24, 2.2, 0])
    st.heading = Math.PI / 2 // heading +x, outward
    for (let i = 0; i < 60 * 12; i++) stepSim(st, env(), seedGenome(7), 1 / 60)
    expect(Math.hypot(st.pos[0], st.pos[2])).toBeLessThan(34)
    expect(st.pos[1]).toBeGreaterThan(terrainHeight(st.pos[0], st.pos[2]))
  })
})

describe('backend payload normalisation (Option B)', () => {
  it('accepts legacy indoor payload and maps states/channels', () => {
    const p = normalizePayload({
      tick: 142,
      fly: { pos: [0, 1.2, 0], vel: [0.5, 0, -0.2], rot: [0, 0.4, 0.1], wing_speed: 1 },
      sensory: { vision_left: 0.85, vision_right: 0.1, looming: 0.9, odor: 0.4 },
      motor: { left_turn: 0.1, right_turn: 0.92, thrust: 0.8, escape: 0.75 },
      state: 'ESCAPING',
      llm: { prompt_summary: 'Looming left', active_neurons: ['LC4_L', 'GF_L'], reasoning: 'escape', latency_ms: 118 },
    })
    expect(p).not.toBeNull()
    expect(p!.state).toBe('EVADING')
    expect(p!.sensory.odor_left).toBeCloseTo(0.2)
    expect(p!.llm.latency_ms).toBe(118)
  })
  it('rejects malformed payloads', () => {
    expect(normalizePayload(null)).toBeNull()
    expect(normalizePayload({ tick: 'x' })).toBeNull()
  })
})

import { clearCameraPosition, pushOutXZ } from './engine'
describe('camera clearance & spawn push-out (video critique fixes)', () => {
  const bush = (x: number, z: number, height = 2.4): Obstacle =>
    ({ id: 9, kind: 'bush', pos: [x, terrainHeight(x, z), z], radius: 0.7, height })
  it('clear path leaves desired camera unchanged (above terrain)', () => {
    const out = clearCameraPosition([0, 1.8, 0], [1, 4.2, 6.4], [bush(-6, -6)])
    expect(out[0]).toBeCloseTo(1); expect(out[2]).toBeCloseTo(6.4)
  })
  it('camera stops before a bush on the fly→camera segment, never inside it', () => {
    const fly: [number, number, number] = [0, 1.6, 0]
    const out = clearCameraPosition(fly, [0, 2.2, 6.4], [bush(0, 3.2)])
    const dBush = Math.hypot(out[0] - 0, out[2] - 3.2)
    const dFly = Math.hypot(out[0] - fly[0], out[2] - fly[2])
    expect(dBush).toBeGreaterThan(0.7) // outside bush radius
    expect(dFly).toBeGreaterThan(1.2) // still a usable shot
    expect(out[2]).toBeLessThan(3.2) // stopped on fly side
  })
  it('obstacle right behind fly lifts camera over it instead of collapsing', () => {
    const out = clearCameraPosition([0, 1.6, 0], [0, 2.0, 6.4], [bush(0, 0.9)])
    expect(Math.hypot(out[0], out[2])).toBeGreaterThanOrEqual(1.9)
    expect(out[1]).toBeGreaterThan(1.6)
  })
  it('camera never goes under terrain', () => {
    const out = clearCameraPosition([20, 1.2, 20], [24, -3, 26], [])
    expect(out[1]).toBeGreaterThanOrEqual(terrainHeight(out[0], out[2]) + 0.6 - 1e-9)
  })
  it('pushOutXZ enforces minimum spawn distance, leaves far points alone', () => {
    const near = pushOutXZ([0.4, 0, 0], [0, 1.6, 0], 2.6)
    expect(Math.hypot(near[0], near[2])).toBeCloseTo(2.6)
    expect(pushOutXZ([5, 0, 5], [0, 1.6, 0], 2.6)).toEqual([5, 0, 5])
    const onTop = pushOutXZ([0, 0, 0], [0, 1.6, 0], 2.6)
    expect(Math.hypot(onTop[0], onTop[2])).toBeCloseTo(2.6)
  })
})

describe('control modes (separated, no silent reflex override)', () => {
  it('evolved_mlp: looming threat does NOT trigger reflex escape state', () => {
    const st = createSim(11, [0, 1.8, 0]); st.heading = 0
    stepSim(st, env({ threat: [0, 1.8, -1.6] }), seedGenome(7), 1 / 60, 'evolved_mlp')
    expect(st.state).not.toBe('EVADING')
    expect(st.motor.escape).toBe(0)
  })
  it('reflex_baseline: threat escapes with a zero genome (policy ignored)', () => {
    const st = createSim(11, [0, 1.8, 0]); st.heading = 0
    const zero = new Float32Array(GENOME_LEN)
    stepSim(st, env({ threat: [0, 1.8, -1.6] }), zero, 1 / 60, 'reflex_baseline')
    expect(st.state).toBe('EVADING')
    expect(st.motor.escape).toBeGreaterThan(0.3)
  })
  it('normalizePayload carries pathways, llm status, world', () => {
    const p = normalizePayload({
      tick: 7,
      fly: { pos: [0, 1, 0], vel: [0, 0, 0], rot: [0, 0, 0], wing_speed: 1 },
      sensory: { looming: 0.5 }, motor: { thrust: 0.5 }, state: 'EVADING',
      llm: { status: 'offline', prompt_summary: '', latency_ms: 0 },
      pathways: { nodes: [{ id: 'S_looming_0', role: 'sensory', label: 'looming', activation: 0.9 }],
                  edges: [{ pre: 'S_looming_0', post: 'M_escape_jump_0', weight: 0.2, sign: 1, transmitter: 'acetylcholine', contribution: 0.18 }],
                  top_motor_chain: ['S_looming_0', 'M_escape_jump_0'], caveat: 'x', source: 'connectome_top_pathways' },
      world: { obstacles: [], foods: [{ id: 1, pos: [1, 0.3, 2] }], threat: null, light_on: true },
      mode: 'connectome_rate',
    })
    expect(p!.llm.status).toBe('offline')
    expect(p!.pathways!.edges[0].sign).toBe(1)
    expect(p!.world!.foods).toHaveLength(1)
    expect(p!.mode).toBe('connectome_rate')
  })
})

describe('stability (video jitter/flip/ground-clip regression)', () => {
  it('turn rate, roll and pitch stay bounded under threat + obstacles', () => {
    const st = createSim(7, [0, 1.4, 6])
    const e = env({ obstacles: [rock(0, 2), rock(2, 0), rock(-2, 3)], threat: [0, 1.6, 9] })
    let maxTurn = 0, maxRoll = 0, maxPitch = 0, prevHeading = st.heading, maxStep = 0
    for (let i = 0; i < 60 * 12; i++) {
      stepSim(st, e, seedGenome(), 1 / 60)
      maxTurn = Math.max(maxTurn, Math.abs(st.turnRate))
      maxRoll = Math.max(maxRoll, Math.abs(st.roll))
      maxPitch = Math.max(maxPitch, Math.abs(st.pitch))
      const dh = Math.abs(Math.atan2(Math.sin(st.heading - prevHeading), Math.cos(st.heading - prevHeading)))
      maxStep = Math.max(maxStep, dh); prevHeading = st.heading
      expect(st.pos[1]).toBeGreaterThanOrEqual(terrainHeight(st.pos[0], st.pos[2]) + 0.37)
    }
    expect(maxTurn).toBeLessThanOrEqual(2.55)
    expect(maxRoll).toBeLessThanOrEqual(0.61)
    expect(maxPitch).toBeLessThanOrEqual(0.43)
    expect(maxStep).toBeLessThan(0.06) // no per-frame heading flips
  })
  it('never clips terrain while cruising over slopes', () => {
    const st = createSim(3, [-14, terrainHeight(-14, 8) + 0.5, 8])
    for (let i = 0; i < 60 * 20; i++) {
      stepSim(st, env(), seedGenome(), 1 / 60)
      expect(st.pos[1] - terrainHeight(st.pos[0], st.pos[2])).toBeGreaterThanOrEqual(0.37)
      expect(Number.isFinite(st.pos[0] + st.pos[1] + st.pos[2])).toBe(true)
    }
  })
})

import { isBrowserOwnedMode, swoopThreat } from './engine'
describe('Fix 1: browser-owned modes + reflex looming + swoop', () => {
  it('reflex_baseline and evolved_mlp are browser-owned; connectome modes are not', () => {
    expect(isBrowserOwnedMode('reflex_baseline')).toBe(true)
    expect(isBrowserOwnedMode('evolved_mlp')).toBe(true)
    expect(isBrowserOwnedMode('connectome_rate')).toBe(false)
    expect(isBrowserOwnedMode('connectome_spiking')).toBe(false)
  })
  it('reflex: threat spawn raises looming sensor, ESCAPE > 0.3, EVADING', () => {
    const st = createSim(11, [0, 1.6, 6]); st.heading = 0
    // looming-button target: 2.2 m ahead, swoop entry offset like the store
    const target: [number, number, number] = [0, 2.0, 3.8]
    let from: [number, number, number] = [target[0] + 2.4, target[1] + 1.6, target[2] - 2.4]
    let maxLooming = 0, maxEscape = 0, evadedAt = -1
    for (let i = 0; i < 90; i++) {
      from = swoopThreat(from, target, 1 / 60)
      stepSim(st, env({ threat: from }), seedGenome(7), 1 / 60, 'reflex_baseline')
      maxLooming = Math.max(maxLooming, st.sensory.looming)
      maxEscape = Math.max(maxEscape, st.motor.escape)
      if (st.state === 'EVADING' && evadedAt < 0) evadedAt = i / 60
    }
    expect(maxLooming).toBeGreaterThan(0.32)
    expect(maxEscape).toBeGreaterThan(0.3)
    expect(evadedAt).toBeGreaterThanOrEqual(0)
    expect(evadedAt).toBeLessThan(1) // escapes within 1 s of spawn
  })
  it('swoop converges on target and is frame-rate independent', () => {
    const target: [number, number, number] = [0, 2, 0]
    let a: [number, number, number] = [5, 5, -5]
    for (let i = 0; i < 180; i++) a = swoopThreat(a, target, 1 / 60)
    expect(Math.hypot(a[0] - target[0], a[1] - target[1], a[2] - target[2])).toBeLessThan(0.01)
    // 1 s at 30 Hz ≈ 1 s at 120 Hz (exponential, not per-frame lerp)
    let b: [number, number, number] = [5, 5, -5]
    let c: [number, number, number] = [5, 5, -5]
    for (let i = 0; i < 30; i++) b = swoopThreat(b, target, 1 / 30)
    for (let i = 0; i < 120; i++) c = swoopThreat(c, target, 1 / 120)
    expect(Math.abs(b[0] - c[0])).toBeLessThan(0.05)
  })
})
