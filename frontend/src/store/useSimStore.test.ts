import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  appendEvent, backendRef, currentThreatPos, dedupePathways, derivePills,
  mergeBackendEvents, nextStableState, reconcileWorldEcho, sameFoods,
  sameObstacles, shouldPublishTelemetry, simRef, sortEvents,
  useSimStore, MAX_EVENTS, PENDING_WORLD_MS,
  type BackendHealth, type StableState, type TickPayload,
} from './useSimStore'
import { createSim, seedGenome, stepSim, terrainHeight, swoopThreat, type Env } from '../sim/engine'
import { placementLanding, resolvePlacementPoint } from '../sim/placement'

const sent: Record<string, unknown>[] = []
const S = () => useSimStore.getState()

function resetStore() {
  sent.length = 0
  backendRef.send = (msg) => { sent.push(msg) }
  simRef.sim = createSim(11)
  simRef.threatUntil = 0
  useSimStore.setState({
    tick: 100, state: 'CRUISING', events: [],
    foods: [], obstacles: [], counts: { foods: 0, obstacles: 0 },
    placement: 'none', controlMode: 'connectome_rate',
    connection: 'connected', paused: false, cameraMode: 'chase',
    engineSelection: 'auto', engineSource: 'backend',
    workerStatus: 'off', workerError: null, workerInfo: null,
    shuffleSeed: null, shuffleReport: null, clientChallenge: null,
    threatActive: false, threatPos: null, backendMode: null,
    decoderCalibration: null, commandComponents: null,
    seq: null, health: null,
    llm: { status: 'offline', prompt_summary: '', sensory_injection: {},
      interpreted_intent: '', active_neurons: [], reasoning: '',
      latency_ms: 0, provenance: 'none' },
  })
}
beforeEach(resetStore)

const payload = (patch: Partial<TickPayload> = {}): TickPayload => ({
  tick: 500, state: 'FORAGING',
  fly: { pos: [9, 2, 9], vel: [0, 0, 0], rot: [0, 0, 0], wing_speed: 1 },
  sensory: {
    vision_left: 0, vision_center: 0, vision_right: 0, looming: 0.9,
    odor_left: 0.5, odor_right: 0.5, odor: 0.5, ground: 0, light: 0.85,
    ray_distances: [],
  },
  motor: { left_turn: 0, right_turn: 0, thrust: 0.5, escape: 0.8, climb: 0, dive: 0, pitch: 0 },
  llm: {
    status: 'idle', prompt_summary: 'backend', sensory_injection: {},
    interpreted_intent: '', active_neurons: [], reasoning: '',
    latency_ms: 0, provenance: 'test',
  },
  mode: 'connectome_rate',
  ...patch,
})

describe('browser-owned modes vs backend telemetry', () => {
  it('reflex: backend tick is meta-only, local telemetry untouched', () => {
    S().setControlMode('reflex_baseline')
    const before = { tick: S().tick, state: S().state, looming: S().sensory.looming }
    S().setTelemetry(payload({
      decoderCalibration: { escape_gain: 15 },
      world: { obstacles: [], foods: [], threat: [1, 2, 3], light_on: false },
    }))
    expect(S().tick).toBe(before.tick)
    expect(S().state).toBe(before.state)
    expect(S().sensory.looming).toBe(before.looming)
    expect(S().threatActive).toBe(false) // world not overwritten either
    expect(S().backendMode).toBe('connectome_rate') // meta still lands
    expect(S().decoderCalibration).toEqual({ escape_gain: 15 })
  })

  it('evolved_mlp: same guard; local-origin payload still updates', () => {
    S().setControlMode('evolved_mlp')
    S().setTelemetry(payload())
    expect(S().tick).toBe(100)
    expect(S().backendMode).toBe('connectome_rate') // meta landed
    S().setTelemetry(payload({ tick: 101, mode: 'evolved_mlp' }), 'local')
    expect(S().tick).toBe(101)
    expect(S().state).toBe('FORAGING')
    // local payload mode must not masquerade as backend-reported mode
    expect(S().backendMode).toBe('connectome_rate')
  })

  it('connectome: backend world owns threat pos + counts, events merge once', () => {
    S().setTelemetry(payload({
      events: [{ tick: 500, text: 't=500 | placed food @ (1.0, 2.0)' }],
      world: {
        obstacles: [{ id: 1, kind: 'rock', pos: [0, 0, 0], radius: 0.5, height: 0.5 }],
        foods: [{ id: 2, pos: [1, 0.3, 2] }],
        threat: [4, 2.4, -3], light_on: true,
        counts: { foods: 1, obstacles: 1 },
      },
    }))
    expect(S().tick).toBe(500)
    expect(S().threatActive).toBe(true)
    expect(S().threatPos).toEqual([4, 2.4, -3])
    expect(currentThreatPos()).toEqual([4, 2.4, -3]) // live mesh position
    expect(S().counts).toEqual({ foods: 1, obstacles: 1 })
    const lines = S().events.filter(e => e.text.includes('placed food'))
    expect(lines).toHaveLength(1)
    // identical echo next tick must not double-log
    S().setTelemetry(payload({
      tick: 501,
      events: [{ tick: 500, text: 't=500 | placed food @ (1.0, 2.0)' }],
    }))
    expect(S().events.filter(e => e.text.includes('placed food'))).toHaveLength(1)
  })
})

describe('reflex looming escape (spawn → sensor → ESCAPE → EVADING)', () => {
  it('triggerThreat in reflex raises looming, escape > 0.3, EVADING', () => {
    S().setControlMode('reflex_baseline')
    simRef.sim.pos = [0, 1.6, 6]
    simRef.sim.heading = 0
    S().triggerThreat()
    expect(S().threatActive).toBe(true)
    expect(S().events[0].text).toContain('looming threat spawned')
    // Drive the same loop MockEngine drives: swoop + stepSim reflex.
    let maxLooming = 0, maxEscape = 0, evaded = false
    for (let i = 0; i < 90; i++) {
      simRef.threatFrom = swoopThreat(simRef.threatFrom, simRef.threatPos, 1 / 60)
      const env: Env = {
        obstacles: [], foods: [], lightOn: true,
        threat: simRef.sim.time < simRef.threatUntil ? simRef.threatFrom : null,
      }
      stepSim(simRef.sim, env, seedGenome(7), 1 / 60, 'reflex_baseline')
      maxLooming = Math.max(maxLooming, simRef.sim.sensory.looming)
      maxEscape = Math.max(maxEscape, simRef.sim.motor.escape)
      if (simRef.sim.state === 'EVADING') evaded = true
    }
    expect(maxLooming).toBeGreaterThan(0.32)
    expect(maxEscape).toBeGreaterThan(0.3)
    expect(evaded).toBe(true)
    // browser-owned: rendered threat = local swoop position
    expect(currentThreatPos()).toEqual(simRef.threatFrom)
  })

  it('placed threat lands at ghost + 2.2 and logs once', () => {
    S().setPlacement('threat')
    S().placeAt([2, 0, 3])
    const ground = resolvePlacementPoint([2, 0, 3])!
    expect(S().threatPos).toEqual(placementLanding('threat', ground))
    expect(S().threatPos![1]).toBeCloseTo(terrainHeight(2, 3) + 2.2)
    expect(S().events.filter(e => e.text.includes('placed threat'))).toHaveLength(1)
    expect(sent).toContainEqual({ type: 'spawn_threat', pos: S().threatPos })
  })
})

describe('placement: ghost point is the landing point', () => {
  it('food placed exactly at the clicked point, even on top of the fly', () => {
    simRef.sim.pos = [1, 1.6, 1]
    S().setPlacement('food')
    S().placeAt([1.1, 0, 1.1]) // inside the old 2.6 m push-out radius
    const ground = resolvePlacementPoint([1.1, 0, 1.1])!
    expect(S().foods).toHaveLength(1)
    expect(S().foods[0].pos).toEqual(placementLanding('food', ground))
    expect(S().counts.foods).toBe(1)
    expect(S().placement).toBe('none')
    expect(S().events[0].text).toContain('placed food @ (1.1, 1.1)')
  })

  it('obstacle is the rock the ghost showed, grounded at the ring', () => {
    S().setPlacement('obstacle')
    S().placeAt([-3, 0, -2])
    const o = S().obstacles[0]
    expect(o.kind).toBe('rock')
    expect(o.pos).toEqual(resolvePlacementPoint([-3, 0, -2]))
    expect(S().counts.obstacles).toBe(1)
    expect(sent[0]).toMatchObject({ type: 'place_obstacle', kind: 'rock' })
  })

  it('edge click clamps and the log shows the clamped point', () => {
    S().setPlacement('food')
    S().placeAt([80, 0, 60])
    expect(Math.hypot(S().foods[0].pos[0], S().foods[0].pos[2])).toBeCloseTo(28)
    expect(S().events[0].text).toContain('(22.4, 16.8)')
  })

  it('rapid clicks each log once; cancel logs and disarms', () => {
    for (let i = 0; i < 3; i++) {
      S().setPlacement('food')
      S().placeAt([i, 0, i])
    }
    expect(S().events.filter(e => e.text.includes('placed food'))).toHaveLength(3)
    S().setPlacement('obstacle')
    S().cancelPlacement()
    expect(S().placement).toBe('none')
    expect(S().events[0].text).toContain('placement cancelled (obstacle)')
    S().cancelPlacement() // not armed: no extra line
    expect(S().events.filter(e => e.text.includes('cancelled'))).toHaveLength(1)
  })
})

describe('action logging, counts, clear', () => {
  it('mode/camera/pause/reset each log once with tick; no-op changes do not', () => {
    S().setControlMode('reflex_baseline')
    S().setControlMode('reflex_baseline') // no-op
    S().setCamera('orbit')
    S().setCamera('orbit') // no-op
    S().togglePause()
    S().togglePause()
    S().resetFly()
    const texts = S().events.map(e => e.text)
    expect(texts.filter(t => t.includes('mode connectome_rate → reflex_baseline'))).toHaveLength(1)
    expect(texts.filter(t => t.includes('camera → orbit'))).toHaveLength(1)
    expect(texts.filter(t => t.endsWith('| paused'))).toHaveLength(1)
    expect(texts.filter(t => t.endsWith('| resumed'))).toHaveLength(1)
    expect(texts.filter(t => t.includes('reset fly'))).toHaveLength(1)
    expect(S().events.every(e => e.text.startsWith(`t=${e.tick} |`))).toBe(true)
  })

  it('clearObjects sends clear_objects, empties lists/counts/threat, logs', () => {
    S().setPlacement('food'); S().placeAt([0, 0, 0])
    S().setPlacement('obstacle'); S().placeAt([2, 0, 2])
    S().triggerThreat()
    expect(S().counts).toEqual({ foods: 1, obstacles: 1 })
    S().clearObjects()
    expect(sent).toContainEqual({ type: 'clear_objects' })
    expect(S().foods).toEqual([])
    expect(S().obstacles).toEqual([])
    expect(S().counts).toEqual({ foods: 0, obstacles: 0 })
    expect(S().threatActive).toBe(false)
    expect(S().threatPos).toBeNull()
    expect(S().events[0].text).toContain('cleared objects (1 foods, 1 obstacles, threat)')
  })

  it('zero objects: remove/clear are safe and honest in the log', () => {
    S().removeObstacle()
    expect(S().events[0].text).toContain('none to remove')
    expect(sent).toEqual([]) // nothing sent for a no-op removal
    S().clearObjects()
    expect(S().counts).toEqual({ foods: 0, obstacles: 0 })
    expect(S().events[0].text).toContain('cleared objects (0 foods, 0 obstacles)')
  })

  it('event log caps at 12 visible lines, newest first', () => {
    for (let i = 0; i < 20; i++) S().logEvent(`action ${i}`)
    expect(S().events).toHaveLength(MAX_EVENTS)
    expect(S().events[0].text).toContain('action 19')
  })

  it('user lines do not eat state-transition dedupe window', () => {
    S().setTelemetry(payload({ tick: 130, state: 'EVADING' })) // urgent: logs
    S().logEvent('placed food @ (0.0, 0.0)')
    S().setTelemetry(payload({ tick: 131, state: 'CRUISING' })) // 1 tick later: deduped
    const stateLines = S().events.filter(e => e.kind === 'state')
    expect(stateLines).toHaveLength(1)
    expect(S().events.some(e => e.kind === 'user')).toBe(true)
  })
})

describe('event helpers (pure)', () => {
  it('appendEvent never dedupes identical user actions', () => {
    let ev = appendEvent([], { tick: 5, text: 't=5 | placed food', kind: 'user' })
    ev = appendEvent(ev, { tick: 5, text: 't=5 | placed food', kind: 'user' })
    expect(ev).toHaveLength(2)
  })

  it('mergeBackendEvents drops exact echoes, keeps new lines', () => {
    const existing = [{ tick: 5, text: 't=5 | placed food @ (0.0, 0.0)', kind: 'user' as const }]
    const merged = mergeBackendEvents(existing, [
      { tick: 5, text: 't=5 | placed food @ (0.0, 0.0)' },
      { tick: 6, text: 't=6 | backend note' },
    ])
    expect(merged).toHaveLength(2)
    expect(merged[0].text).toContain('backend note')
  })
})

describe('Phase 3 LLM log single-truth', () => {
  it('LLM completion logged once per request_id, mock line dropped', () => {
    useSimStore.setState({ events: [{ tick: 0, text: 't=0 | Outdoor mock simulation started', kind: 'state' }] })
    const llm = { status: 'ok' as const, prompt_summary: 'Explain', sensory_injection: {},
      interpreted_intent: 'x', active_neurons: [], reasoning: 'x', latency_ms: 15000,
      provenance: 'inferway:m', request_id: 7, kind: 'explain',
      grounding: { validated: true, rejected_numbers: [], snapshot_tick: 500 } }
    S().setTelemetry(payload({ llm }))
    S().setTelemetry(payload({ llm, tick: 501 }))
    const texts = S().events.map(e => e.text)
    expect(texts.filter(t => t.includes('LLM explain #7'))).toHaveLength(1)
    expect(texts.some(t => t.includes('Outdoor mock'))).toBe(false)
    expect(texts.some(t => t.includes('Explain →'))).toBe(false)
  })
})

describe('performance + audit leftovers', () => {
  it('telemetry publish capped at 10Hz, urgent bypasses', () => {
    expect(shouldPublishTelemetry(1000, 1050, false)).toBe(false)
    expect(shouldPublishTelemetry(1000, 1100, false)).toBe(true)
    expect(shouldPublishTelemetry(1000, 1010, true)).toBe(true)
  })
  it('pathway duplicates deduped, strongest edge kept', () => {
    const out = dedupePathways({
      nodes: [{ id: 'a', role: 'sensory', label: 'a', activation: 1 },
              { id: 'a', role: 'sensory', label: 'a', activation: 2 },
              { id: 'b', role: 'motor', label: 'b', activation: 1 }],
      edges: [{ pre: 'a', post: 'b', weight: 1, sign: 1, transmitter: '', contribution: 0.2 },
              { pre: 'a', post: 'b', weight: 1, sign: 1, transmitter: '', contribution: 0.9 }],
      top_motor_chain: [], caveat: '', source: 'test',
    })
    expect(out.nodes).toHaveLength(2)
    expect(out.edges).toHaveLength(1)
    expect(out.edges[0].contribution).toBe(0.9)
  })
  it('world identity helpers detect unchanged content', () => {
    const ob = [{ id: 1, kind: 'rock' as const, pos: [1, 0, 2] as [number, number, number], radius: 0.5, height: 0.5 }]
    expect(sameObstacles(ob, [{ ...ob[0], pos: [1, 0, 2] }])).toBe(true)
    expect(sameObstacles(ob, [{ ...ob[0], pos: [2, 0, 2] }])).toBe(false)
    expect(sameFoods([{ id: 1, pos: [0, 0, 0] }], [{ id: 1, pos: [0, 0, 0] }])).toBe(true)
  })
  it('state pill hysteresis: flap held, urgent immediate', () => {
    let s: StableState = { shown: 'CRUISING', candidate: 'CRUISING', count: 0 }
    s = nextStableState(s, 'AVOIDING'); expect(s.shown).toBe('CRUISING')
    s = nextStableState(s, 'FORAGING'); expect(s.shown).toBe('CRUISING')
    s = nextStableState(s, 'FORAGING'); s = nextStableState(s, 'FORAGING')
    expect(s.shown).toBe('FORAGING')
    s = nextStableState(s, 'EVADING'); expect(s.shown).toBe('EVADING')
  })
})

const healthOk = (): BackendHealth => ({
  llm_status: 'connected', connectome: null,
  ollama: { available: true, model: 'm' },
  llm_provider: 'inferway',
  llm: { provider: 'inferway', available: true, model: 'm' },
})
const llmPending = {
  status: 'pending' as const, prompt_summary: '', sensory_injection: {},
  interpreted_intent: '', active_neurons: [], reasoning: '',
  latency_ms: 0, provenance: 'inferway:m', request_id: 3, kind: 'explain',
}

describe('frontend truth: pills never degrade on absent evidence', () => {
  it('derivePills: PENDING payload + degraded connection still reads live', () => {
    const pills = derivePills('connectome-only',
      { ...llmPending }, null)
    expect(pills.connLabel).toBe('BACKEND CONNECTOME')
    expect(pills.llmLabel).toBe('LLM · PENDING') // never LLM OFFLINE·PENDING
    expect(pills.llmAvailable).toBe(true)
  })

  it('derivePills: offline payload + available health = idle lane, live', () => {
    const pills = derivePills('connectome-only',
      { ...llmPending, status: 'offline' }, healthOk())
    expect(pills.connLabel).toBe('BACKEND CONNECTOME')
    expect(pills.llmLabel).toBe('LLM INFERWAY FREE LANE · IDLE')
  })

  it('derivePills: truly offline (payload + health agree) stays connectome-only', () => {
    const h = healthOk(); h.llm!.available = false; h.ollama.available = false
    const pills = derivePills('connectome-only',
      { ...llmPending, status: 'offline' }, h)
    expect(pills.connLabel).toBe('BACKEND · CONNECTOME-ONLY')
    expect(pills.llmLabel).toContain('OFFLINE')
  })

  it('null health poll keeps last-known health; mode switch keeps pills', () => {
    S().setHealth(healthOk())
    S().setTelemetry(payload({ llm: llmPending }))
    expect(S().connection).toBe('connected')
    S().setHealth(null) // starved /health in spiking mode
    expect(S().health?.llm?.available).toBe(true)
    S().setControlMode('connectome_spiking')
    expect(S().connection).toBe('connected')
    expect(S().llm.status).toBe('pending')
    // health-derived downgrade cannot override pending evidence
    S().setConnection('connectome-only')
    expect(S().connection).toBe('connected')
  })

  it('pending payload upgrades a degraded connection immediately', () => {
    useSimStore.setState({ connection: 'connectome-only' })
    S().setTelemetry(payload({ llm: llmPending }))
    expect(S().connection).toBe('connected')
  })
})

describe('frontend truth: optimistic counts vs stale world echo', () => {
  const world = (obstacles: number) => ({
    obstacles: Array.from({ length: obstacles }, (_, i) => ({
      id: i + 1, kind: 'rock' as const, pos: [i, 0, 0] as [number, number, number],
      radius: 0.5, height: 0.5,
    })),
    foods: [], threat: null, light_on: true,
    counts: { foods: 0, obstacles },
  })

  it('-Obs: stale echo does not resurrect the removed obstacle/count', () => {
    S().addObstacle(); S().addObstacle()
    expect(S().counts.obstacles).toBe(2)
    S().removeObstacle()
    expect(S().counts.obstacles).toBe(1) // immediate
    // in-flight echo from before the removal (still 2)
    S().setTelemetry(payload({ tick: 501, world: world(2) }))
    expect(S().counts.obstacles).toBe(1)
    expect(S().obstacles).toHaveLength(1)
    // reconciling echo (1) is accepted as backend truth
    S().setTelemetry(payload({ tick: 502, world: world(1) }))
    expect(S().counts.obstacles).toBe(1)
    expect(S().obstacles).toHaveLength(1)
  })

  it('Clear: stale echo does not resurrect cleared objects', () => {
    S().addObstacle(); S().dropFood()
    S().clearObjects()
    expect(S().counts).toEqual({ foods: 0, obstacles: 0 })
    S().setTelemetry(payload({ tick: 501, world: world(1) }))
    expect(S().counts).toEqual({ foods: 0, obstacles: 0 })
    expect(S().obstacles).toEqual([])
  })

  it('pending window expiry returns truth to the backend', () => {
    const t0 = performance.now()
    const spy = vi.spyOn(performance, 'now').mockReturnValue(t0)
    try {
      S().addObstacle()
      expect(reconcileWorldEcho({ foods: 0, obstacles: 0 }, false, t0)).toBe('stale')
      expect(reconcileWorldEcho({ foods: 0, obstacles: 0 }, false,
        t0 + PENDING_WORLD_MS + 1)).toBe('accept')
    } finally { spy.mockRestore() }
  })
})

describe('frontend truth: chronological event log', () => {
  it('late backend line with older tick slots below newer lines', () => {
    S().logEvent('user action') // tick 100
    const merged = mergeBackendEvents(S().events, [
      { tick: 90, text: 't=90 | older backend line' },
      { tick: 110, text: 't=110 | newer backend line' },
    ])
    expect(merged.map(e => e.tick)).toEqual([110, 100, 90])
  })

  it('same-tick lines keep insertion order, newest first', () => {
    let ev = appendEvent([], { tick: 5, text: 't=5 | first', kind: 'user' })
    ev = appendEvent(ev, { tick: 5, text: 't=5 | second', kind: 'user' })
    expect(ev.map(e => e.text)).toEqual(['t=5 | second', 't=5 | first'])
    expect(sortEvents(ev)).toEqual(ev)
  })

  it('user line stamps newest backend tick, not throttled HUD tick', () => {
    S().setTelemetry(payload({ tick: 5000 }))
    useSimStore.setState({ tick: 4980 }) // HUD publish lagging behind
    S().logEvent('clicked now')
    expect(S().events[0].tick).toBe(5000)
  })
})

describe('frontend truth: reset immediate UI + seq', () => {
  it('tick/seq/state reset in the click; stale tick dropped; echo accepted', () => {
    S().setTelemetry(payload({ tick: 500, seq: 900, state: 'EVADING' }))
    expect(S().seq).toBe(900)
    S().resetFly()
    expect(S().tick).toBe(0)
    expect(S().seq).toBeNull()
    expect(S().state).toBe('CRUISING')
    expect(S().stableState.shown).toBe('CRUISING')
    expect(S().events[0].text).toContain('t=0 | reset fly')
    // stale pre-reset tick in flight must not resurrect the old run
    S().setTelemetry(payload({ tick: 501, seq: 901, state: 'EVADING' }))
    expect(S().tick).toBe(0)
    expect(S().seq).toBeNull()
    // first post-reset echo (tick + seq restarted) is accepted
    S().setTelemetry(payload({ tick: 2, seq: 2, state: 'CRUISING' }))
    expect(S().tick).toBe(2)
    expect(S().seq).toBe(2)
    // post-reset lines sort above the previous run despite low tick
    expect(S().events[0].text).toContain('reset fly')
  })
})

describe('engine arbitration (worker / backend / reflex)', () => {
  it('auto: reflex while loading, worker when ready, backend when live', async () => {
    const { deriveEngineSource } = await import('./useSimStore')
    const base = { engineSelection: 'auto' as const,
      controlMode: 'connectome_rate' as const }
    expect(deriveEngineSource({ ...base, connection: 'mock',
      workerStatus: 'loading' })).toBe('reflex')
    expect(deriveEngineSource({ ...base, connection: 'mock',
      workerStatus: 'ready' })).toBe('worker')
    expect(deriveEngineSource({ ...base, connection: 'connected',
      workerStatus: 'ready' })).toBe('backend')
    expect(deriveEngineSource({ ...base, connection: 'mock',
      workerStatus: 'error' })).toBe('reflex')
  })
  it('explicit worker is never overridden by backend waking', async () => {
    const { deriveEngineSource } = await import('./useSimStore')
    expect(deriveEngineSource({ engineSelection: 'worker',
      controlMode: 'connectome_rate', connection: 'connected',
      workerStatus: 'ready' })).toBe('worker')
    expect(deriveEngineSource({ engineSelection: 'reflex',
      controlMode: 'connectome_rate', connection: 'connected',
      workerStatus: 'ready' })).toBe('reflex')
  })
  it('spiking never silently runs the rate worker', async () => {
    const { deriveEngineSource } = await import('./useSimStore')
    expect(deriveEngineSource({ engineSelection: 'auto',
      controlMode: 'connectome_spiking', connection: 'mock',
      workerStatus: 'ready' })).toBe('reflex')
    expect(deriveEngineSource({ engineSelection: 'auto',
      controlMode: 'connectome_spiking', connection: 'connected',
      workerStatus: 'ready' })).toBe('backend')
  })
  it('worker pill label is prominent and truthful', () => {
    const pills = derivePills('mock',
      { status: 'offline', prompt_summary: '', sensory_injection: {},
        interpreted_intent: '', active_neurons: [], reasoning: '',
        latency_ms: 0, provenance: 'none' }, null, 'worker', 'ready')
    expect(pills.connLabel).toBe('CONNECTOME (browser worker)')
  })
})
