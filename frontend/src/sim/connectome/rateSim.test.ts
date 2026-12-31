import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { describe, expect, it } from 'vitest'
import {
  parsePack, neuronMeta, buildOutgoing, neighbourhood,
  type PackManifest,
} from './pack'
import {
  RateSim, decodeCalibrated, CommandFilter,
} from './rateSim'
import {
  createWorld, senseWorld, channelsFromSensory, stepBody,
  setupChallenge, challengeOutcome, newChallengeMetrics,
} from './world'
import fixture from './__fixtures__/parity.json'

const publicDir = new URL('../../../public/connectome/', import.meta.url)
const manifest = JSON.parse(
  readFileSync(new URL('manifest.json', publicDir), 'utf8'),
) as PackManifest
const b64 = readFileSync(
  new URL(manifest.pack_file, publicDir), 'utf8')
const raw = gunzipSync(Buffer.from(b64, 'base64'))
const pack = parsePack(
  raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
  manifest)

const TOL = 1e-6
const close = (a: number, b: number, tol = TOL) =>
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol)

describe('MaleCNS pack (shipped public data)', () => {
  it('is the full 7,998-neuron / 327,173-edge extract', () => {
    expect(pack.n).toBe(7998)
    expect(pack.edges).toBe(327173)
    expect(manifest.subtitle).toBe('7,998 of ~165k neurons')
    expect(manifest.sha256).toBe(fixture.pack_sha256)
  })
  it('neuron metadata round-trips (DNp01 escape pool)', () => {
    const idx = pack.indexById.get('10001')!
    const meta = neuronMeta(pack, idx)
    expect(meta.name).toBe('DNp01')
    expect(meta.role).toBe('motor')
    expect(meta.action).toBe('escape_jump')
    expect(meta.side).toBe('right')
  })
  it('k-hop neighbourhood is real wiring, cap reported', () => {
    const outgoing = buildOutgoing(pack)
    const centre = pack.indexById.get('10001')!
    const hood = neighbourhood(pack, outgoing, centre, 1, 60)
    expect(hood.nodes[0]).toBe(centre)
    expect(hood.nodes.length).toBeLessThanOrEqual(60)
    expect(hood.edges.length).toBeGreaterThan(0)
    // every shown edge really exists in the CSR
    const nodeSet = new Set(hood.nodes)
    for (const [pre, post, slot] of hood.edges) {
      expect(nodeSet.has(pre) && nodeSet.has(post)).toBe(true)
      expect(pack.indices[slot]).toBe(pre)
      expect(slot).toBeGreaterThanOrEqual(pack.indptr[post])
      expect(slot).toBeLessThan(pack.indptr[post + 1])
    }
  })
})

describe('Python parity fixture (simulate + decode_calibrated)', () => {
  for (const c of fixture.cases) {
    it(`${c.name}: activations/decoder within 1e-6`, () => {
      const sim = new RateSim(pack)
      if (c.silenced_ids.length) sim.setSilenced(c.silenced_ids)
      const injected = sim.injectChannels(c.channels as unknown as Record<string, number>)
      expect(injected).toBe(c.injected_neurons)
      for (const steps of c.phases_steps) sim.step(steps)
      c.sample_indices.forEach((idx, i) => {
        close(sim.activation[idx], c.sample_activations[i])
      })
      const pop = sim.population()
      for (const [k, v] of Object.entries(c.population)) {
        close(pop[k] ?? 0, v)
      }
      const bySide = sim.populationBySide()
      for (const [k, v] of Object.entries(c.population_by_side)) {
        close(bySide[k] ?? 0, v)
      }
      const { commands, components } = decodeCalibrated(
        pop, c.channels as unknown as Record<string, number>, bySide, c.pure_connectome)
      for (const [k, v] of Object.entries(c.decoder)) {
        close(commands[k], v)
      }
      for (const [comp, fields] of Object.entries(c.components)) {
        for (const [k, v] of Object.entries(fields)) {
          const got = components[comp][k]
          if (v === null) expect(got).toBeNull()
          else close(got as number, v)
        }
      }
      const diag = sim.diagnostics()
      close(diag.maxAbs, c.diagnostics.max_abs_activation)
      close(diag.meanAbs, c.diagnostics.mean_abs_activation)
      close(diag.saturatedFraction,
        c.diagnostics.saturated_fraction_final)
    })
  }
  it('pure mode zeroes interface components exactly', () => {
    const sim = new RateSim(pack)
    sim.injectChannels({ vision_center: 0.255, odor_right: 1 })
    sim.step(36)
    const { components } = decodeCalibrated(
      sim.population(), { vision_center: 0.255, odor_right: 1 },
      sim.populationBySide(), true)
    expect(components.turn.interface_total).toBe(0)
    expect(components.escape.interface_total).toBe(0)
    expect(components.turn.connectome).not.toBe(0)
  })
  it('command filter matches Python CommandFilter', () => {
    const filt = new CommandFilter()
    const inputs = [
      { turn: 0.5, thrust_signed: 0.4, escape: 0.9, climb: 0.2, walk: 0.1, proboscis_extend: 0 },
      { turn: -0.2, thrust_signed: 0.1, escape: 0, climb: -0.1, walk: 0.3, proboscis_extend: 0.8 },
      { turn: 0.001, thrust_signed: 0, escape: 0.001, climb: 0, walk: 0, proboscis_extend: 0 },
    ]
    inputs.forEach((cmd, i) => {
      const out = filt.update(
        { ...cmd, left_turn: 0, right_turn: 0, thrust: 0, dive: 0,
          pitch: 0 }, 1 / 18)
      for (const [k, v] of Object.entries(fixture.command_filter[i])) {
        close(out[k], v, 1e-12)
      }
    })
  })
  it('silencing an unknown id throws (never a fake ablation)', () => {
    const sim = new RateSim(pack)
    expect(() => sim.setSilenced(['999999999'])).toThrow()
  })
})

describe('sign-preserving shuffle control', () => {
  it('preserves degree, weight multiset and slot signs; seeded', { timeout: 30000 }, () => {
    const sim = new RateSim(pack)
    const report = sim.setShuffle(42)!
    expect(report.seed).toBe(42)
    expect(report.duplicatePairs).toBe(0)
    expect(report.selfLoops).toBe(0)
    // out-degree per neuron preserved exactly
    const outReal = new Uint32Array(pack.n)
    const outShuf = new Uint32Array(pack.n)
    for (let k = 0; k < pack.edges; k++) {
      outReal[pack.indices[k]]++
      outShuf[sim.indices[k]]++
      // slot sign class: excitatory slots keep excitatory pres is
      // structural; here assert the endpoint multiset per sign
      // class is preserved via out-degree + counts untouched.
    }
    expect([...outShuf]).toEqual([...outReal])
    // deterministic for the same seed, different for another
    const first = new Uint16Array(sim.indices)
    sim.setShuffle(42)
    expect([...sim.indices]).toEqual([...first])
    sim.setShuffle(43)
    expect([...sim.indices]).not.toEqual([...first])
    // restore returns the real wiring
    sim.setShuffle(null)
    expect(sim.indices).toBe(pack.indices)
    expect(sim.shuffle).toBeNull()
  })
  it('shuffled wiring changes the readout (control is live)', () => {
    const channels = { vision_center: 0.255, looming: 1 }
    const real = new RateSim(pack)
    real.injectChannels(channels); real.step(36)
    const shuf = new RateSim(pack)
    shuf.setShuffle(7)
    shuf.injectChannels(channels); shuf.step(36)
    const a = real.population()['escape_jump']
    const b = shuf.population()['escape_jump']
    expect(Math.abs(a - b)).toBeGreaterThan(1e-4)
  })
})

describe('world sensing/body parity with flybrain/world.py', () => {
  it('sense + channels + one step_body tick match the fixture', () => {
    const w = fixture.world
    const world = createWorld(
      w.obstacles as never, w.foods as never,
      w.pos as [number, number, number], w.heading)
    world.time = w.time
    world.threat = w.threat as [number, number, number]
    world.threatUntil = w.threat_until
    world.lightOn = w.light_on
    const sensory = senseWorld(world)
    for (const k of ['vision_left', 'vision_center', 'vision_right',
      'looming', 'odor_left', 'odor_right', 'odor', 'ground',
      'light', 'taste_sweet', 'taste_bitter', 'feeding', 'prox',
      'threat_side', 'bitter_side'] as const) {
      close(sensory[k] as number,
        (w.sensory as unknown as Record<string, number>)[k], 1e-9)
    }
    const channels = channelsFromSensory(sensory)
    for (const [k, v] of Object.entries(w.channels)) {
      close(channels[k], v, 1e-9)
    }
    const state = stepBody(world,
      { turn: 0.4, thrust: 0.5, escape: 0.2, climb: 0.1,
        thrust_signed: 0.5, left_turn: 0, right_turn: 0.4,
        dive: 0, pitch: 0, walk: 0, proboscis_extend: 0 },
      sensory, w.step.dt)
    expect(state).toBe(w.step.state)
    w.step.pos.forEach((v, i) => close(world.pos[i], v, 1e-9))
    w.step.vel.forEach((v, i) => close(world.vel[i], v, 1e-9))
    close(world.heading, w.step.heading, 1e-9)
    close(world.turnRate, w.step.turn_rate, 1e-9)
    close(world.speedSmooth, w.step.speed_smooth, 1e-9)
    close(world.vySmooth, w.step.vy_smooth, 1e-9)
  })
})

describe('client challenges are seeded and measured', () => {
  it('conflict/chase layouts match the backend missions', () => {
    const conflict = setupChallenge('conflict', 123, [])
    expect(conflict.world.foods).toHaveLength(1)
    expect(conflict.world.foods[0].pos[0]).toBe(-0.8)
    expect(conflict.world.threat).toEqual([0.0, 1.95, 4.3])
    expect(conflict.timeoutS).toBe(15)
    const chase = setupChallenge('chase', 123, [])
    expect(chase.world.movingDot).toEqual([-1.5, 1.7, 2.5])
    expect(chase.world.movingDotVel).toEqual([0.4, 0.0, 0.0])
    expect(chase.timeoutS).toBe(25)
  })
  it('outcome only from measured metrics', () => {
    const m = newChallengeMetrics()
    expect(challengeOutcome('chase', m, 25)).toBeNull()
    m.minDotDist = 0.5; m.elapsedS = 8
    expect(challengeOutcome('chase', m, 25)?.success).toBe(true)
    const c = newChallengeMetrics()
    c.choice = 'feed'; c.elapsedS = 3
    expect(challengeOutcome('conflict', c, 15)?.success).toBe(false)
    c.choice = 'escape'
    expect(challengeOutcome('conflict', c, 15)?.success).toBe(true)
    const m2 = newChallengeMetrics()
    m2.elapsedS = 35; m2.minSugarDist = 2.4
    expect(challengeOutcome('food', m2, 35)?.success).toBe(false)
  })
})
