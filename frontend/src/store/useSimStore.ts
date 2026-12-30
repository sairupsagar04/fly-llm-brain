import { create } from 'zustand'
import {
  createSim, initialPopulation, isBrowserOwnedMode, pushOutXZ, seedGenome,
  terrainHeight,
  type ControlMode, type FlightState, type Food, type Genome, type Motor,
  type Obstacle, type ObstacleKind, type Sensory, type SimState, type Vec3,
} from '../sim/engine'
import {
  formatXZ, placementLanding, resolvePlacementPoint,
  MAX_FOODS, MAX_OBSTACLES, PLACED_OBSTACLE,
} from '../sim/placement'

export { isBrowserOwnedMode }
import { PoseBuffer, ServerClockMapper, quatFromPose, type PoseSampleMode, type Quat } from '../sim/poseBuffer'

export type { ControlMode, FlightState, Food, Motor, Obstacle, Sensory, Vec3 }
export type CameraMode = 'orbit' | 'chase' | 'pov'
export type PlacementMode = 'none' | 'food' | 'obstacle' | 'threat'
export type LlmStatus = 'offline' | 'idle' | 'pending' | 'ok'
export interface LlmInfo {
  status: LlmStatus
  prompt_summary: string; sensory_injection: Record<string, number>
  interpreted_intent: string; active_neurons: string[]; reasoning: string
  latency_ms: number; provenance: string
  /** Phase 3 grounding — optional, older backends omit. */
  request_id?: number; kind?: string
  pending_since_ms?: number | null
  grounding?: { validated: boolean; rejected_numbers: string[]
                snapshot_tick: number | null } | null
}
export interface PathwayNode { id: string; role: string; label: string; activation: number }
export interface PathwayEdge {
  pre: string; post: string; weight: number; sign: 1 | -1
  transmitter: string; contribution: number
}
export interface Pathways {
  nodes: PathwayNode[]; edges: PathwayEdge[]
  top_motor_chain: string[]; caveat: string; source: string
}
export interface BackendHealth {
  llm_status: string
  connectome: { source_label: string; neurons: number; edges: number
                sign_counts?: Record<string, number>
                license?: string | null; attribution?: string | null } | null
  ollama: { available: boolean; model: string | null; host?: string | null }
  /** Hosted-path provider reporting: 'ollama' (local) | 'inferway'
   *  (hosted free lane) | 'none'. Optional for older backends. */
  llm_provider?: string | null
  llm?: { provider: string | null; available: boolean
          model: string | null; host?: string | null } | null
  /** Phase 0 instrumentation — all optional; older backends omit them. */
  mode?: string | null
  tick_hz?: number | null
  tick_ms?: number | null
  decoder?: Record<string, number> | null
  warnings?: string[]
}
export type SourceMode = 'auto' | 'live' | 'mock'
export type ConnectionState = 'mock' | 'connected' | 'connecting' | 'connectome-only'
export interface TrainingInfo {
  enabled: boolean; speed: 1 | 5 | 20; episode: number; generation: number
  reward: number; bestFitness: number; meanFitness: number; successRate: number
  history: number[]
}
export interface WorldCounts { foods: number; obstacles: number }
export interface TickPayload {
  tick: number
  /** Optional Phase 1 fields; absent on older backends. */
  seq?: number
  serverTimeMs?: number
  decoder?: Record<string, number>
  /** Fix 1 backend contract — all optional, parsed defensively. */
  decoderCalibration?: Record<string, number>
  commandComponents?: Record<string, number>
  events?: SimEvent[]
  fly: { pos: Vec3; vel: Vec3; rot: Vec3; wing_speed: number }
  sensory: Sensory; motor: Motor; state: FlightState; llm: LlmInfo
  training?: TrainingInfo
  pathways?: Pathways
  mode?: ControlMode
  motor_raw?: Record<string, number>
  world?: {
    obstacles: Obstacle[]; foods: Food[]; threat: Vec3 | null
    light_on: boolean; counts?: WorldCounts
  }
}
/** kind separates user actions (never deduped — one click, one line)
 *  from state-transition chatter (deduped) and backend echoes. */
export interface SimEvent { tick: number; text: string; kind?: 'user' | 'state' | 'backend' }

/** Visible event-log cap. User actions are never deduped away; they
 *  only age out past this many newer lines. */
export const MAX_EVENTS = 12

/** Telemetry publish cap: backend ticks at 18 Hz, the HUD/panel
 *  publish at 10 Hz (pose interpolation is unaffected — it reads the
 *  pose buffer, not the store). Urgent changes publish immediately. */
export const TELEMETRY_PUBLISH_MS = 100
export function shouldPublishTelemetry(
  lastPublishMs: number, nowMs: number, urgent: boolean,
): boolean {
  return urgent || nowMs - lastPublishMs >= TELEMETRY_PUBLISH_MS
}

/** Dedupe pathway rows: backend top-edges can repeat a node id or a
 *  pre→post pair; keep the strongest |contribution| per pair. */
export function dedupePathways(p: Pathways): Pathways {
  const nodes = new Map<string, PathwayNode>()
  for (const n of p.nodes) if (!nodes.has(n.id)) nodes.set(n.id, n)
  const edges = new Map<string, PathwayEdge>()
  for (const e of p.edges) {
    const k = `${e.pre}→${e.post}:${e.sign}`
    const prev = edges.get(k)
    if (!prev || Math.abs(e.contribution) > Math.abs(prev.contribution)) {
      edges.set(k, e)
    }
  }
  return { ...p, nodes: [...nodes.values()], edges: [...edges.values()] }
}

/** Keep the previous world array identity when content is unchanged,
 *  so an 18 Hz payload does not remap every obstacle/food mesh. */
export function sameObstacles(a: Obstacle[], b: Obstacle[]): boolean {
  return a.length === b.length && a.every((o, i) => {
    const n = b[i]
    return o.id === n.id && o.kind === n.kind && o.radius === n.radius &&
      o.height === n.height && o.pos[0] === n.pos[0] &&
      o.pos[1] === n.pos[1] && o.pos[2] === n.pos[2]
  })
}
export function sameFoods(a: Food[], b: Food[]): boolean {
  return a.length === b.length && a.every((f, i) =>
    f.id === b[i].id && f.pos[0] === b[i].pos[0] &&
    f.pos[1] === b[i].pos[1] && f.pos[2] === b[i].pos[2])
}

/** State-pill hysteresis: non-urgent states must persist for
 *  STABLE_STATE_TICKS consecutive publishes before the badge flips,
 *  so AVOIDING↔FORAGING flapping does not strobe the pill. Urgent
 *  states (EVADING/LANDED) flip immediately. */
export const STABLE_STATE_TICKS = 3
export interface StableState { shown: FlightState; candidate: FlightState; count: number }
export function nextStableState(s: StableState, next: FlightState): StableState {
  if (next === s.shown) return { shown: next, candidate: next, count: 0 }
  if (next === 'EVADING' || next === 'LANDED') {
    return { shown: next, candidate: next, count: 0 }
  }
  const count = next === s.candidate ? s.count + 1 : 1
  return count >= STABLE_STATE_TICKS
    ? { shown: next, candidate: next, count: 0 }
    : { shown: s.shown, candidate: next, count }
}

/** Prepend one event, capped. Pure so logging rules are unit-testable. */
export function appendEvent(events: SimEvent[], ev: SimEvent): SimEvent[] {
  return [ev, ...events].slice(0, MAX_EVENTS)
}

/** Merge backend payload events, dropping exact tick+text echoes of
 *  lines already shown (the backend confirming a placement the user
 *  already logged must not double-log it). */
export function mergeBackendEvents(events: SimEvent[], incoming: SimEvent[]): SimEvent[] {
  let out = events
  // oldest first so the newest backend line ends up on top
  for (const ev of [...incoming].reverse()) {
    if (out.some(e => e.tick === ev.tick && e.text === ev.text)) continue
    out = appendEvent(out, { ...ev, kind: 'backend' })
  }
  return out
}

/** 60fps mutable simulation — outside React/Zustand. Zustand publishes at 10 Hz. */
export const simRef = {
  sim: createSim(11) as SimState,
  genome: seedGenome(7) as Genome,
  population: initialPopulation(12, 7) as Genome[],
  threatUntil: 0,
  /** Threat destination (placed point / looming target). */
  threatPos: [3, 2.4, -3] as Vec3,
  /** Current swoop position — what the mesh renders and what the
   *  local sensory env senses. Converges on threatPos. */
  threatFrom: [6, 4.5, -7] as Vec3,
  episodeTime: 0,
  generationSeed: 100,
}
/** Backend tick poses awaiting interpolation (Phase 1). */
export const poseBuffer = new PoseBuffer()
export const serverClock = new ServerClockMapper()

/**
 * The single visual pose, recomputed once per frame by PoseDriver
 * (interpolated backend pose, or the direct 60 Hz browser-sim pose in
 * mock mode). FlyModel, CameraRig and Sightlines all read this — never
 * the raw tick pose — so model and camera can no longer disagree.
 */
export const visualPoseRef = {
  pos: [0, 1.6, 6] as Vec3,
  vel: [0, 0, -1] as Vec3,
  heading: 0.3, pitch: 0, roll: 0,
  quat: quatFromPose(0.3, 0, 0) as Quat,
  wingSpeed: 1,
  landed: false,
  mode: 'direct' as PoseSampleMode | 'direct',
  bufferDepth: 0,
  tickAgeMs: 0,
  seq: null as number | null,
  snapCounter: 0,
}

/**
 * Placement ghost ground point, written by terrain pointer-move and
 * read per-frame by the ghost mesh. Deliberately NOT React/Zustand
 * state: pointer-move must never re-render the HUD. Null = no ghost
 * (not armed, pointer off terrain, or cancelled).
 */
export const placementGhostRef: { point: Vec3 | null } = { point: null }

export const trainingRef: TrainingInfo = {
  enabled: false, speed: 1, episode: 1, generation: 0,
  reward: 0, bestFitness: 0, meanFitness: 0, successRate: 0, history: [],
}

/** Registered by App when the backend client exists. Store actions
 *  mirror user mutations to the server; local state still updates so
 *  browser-fallback mode works identically. */
export const backendRef: { send: ((msg: Record<string, unknown>) => void) | null } = { send: null }
const sendMut = (msg: Record<string, unknown>) => backendRef.send?.(msg)

let nextId = 100
const ob = (kind: ObstacleKind, x: number, z: number, radius: number, height: number): Obstacle =>
  ({ id: nextId++, kind, pos: [x, terrainHeight(x, z), z], radius, height })

function defaultObstacles(): Obstacle[] {
  nextId = 1
  return [
    ob('post', -4.5, -3.2, 0.11, 1.2), ob('post', -3, -3.5, 0.11, 1.2),
    ob('post', -1.5, -3.8, 0.11, 1.2), ob('post', 0, -4, 0.11, 1.2),
    ob('post', 1.5, -4.2, 0.11, 1.2), ob('post', 3, -4.3, 0.11, 1.2),
    ob('rock', 3.4, 1.6, 0.55, 0.55), ob('rock', -4.2, 2.8, 0.45, 0.45),
    ob('rock', 6.5, -6, 0.75, 0.7), ob('rock', -7.5, -4.5, 0.65, 0.55),
    ob('bush', -3.2, -6.5, 0.65, 0.9), ob('bush', 5.2, 4.2, 0.7, 0.95),
    ob('bush', -7, 0.5, 0.6, 0.85), ob('bush', 8.5, 0.5, 0.8, 1.05),
    ob('tree', -9.5, -8.5, 0.34, 6.2), ob('tree', 10.5, -7, 0.38, 6.6),
    ob('tree', -11, 5.5, 0.36, 6.4), ob('tree', 11.5, 6, 0.33, 5.9),
    ob('tree', 0.5, -13, 0.4, 6.8),
    ob('branch', 1.2, 4.6, 0.55, 0.35), ob('branch', -4.8, -6.8, 0.6, 0.35),
    ob('flower', -1.8, 3.2, 0.3, 0.55), ob('flower', 3.6, -1.2, 0.3, 0.55),
    ob('flower', -6, 5.5, 0.35, 0.6), ob('flower', 6.2, 6.8, 0.35, 0.6),
  ]
}
function defaultFoods(): Food[] {
  return [
    { id: 1, pos: [-2.6, terrainHeight(-2.6, -4.6) + 0.32, -4.6] },
    { id: 2, pos: [5.2, terrainHeight(5.2, 2.2) + 0.32, 2.2] },
  ]
}

interface SimStore {
  tick: number; seq: number | null
  state: FlightState; stableState: StableState
  sensory: Sensory; motor: Motor; llm: LlmInfo
  events: SimEvent[]; obstacles: Obstacle[]; foods: Food[]
  paused: boolean; cameraMode: CameraMode
  connection: ConnectionState
  source: SourceMode
  controlMode: ControlMode
  pathways: Pathways | null
  health: BackendHealth | null
  lightOn: boolean; threatActive: boolean; placement: PlacementMode
  showRays: boolean; toggleRays: () => void
  showDevMeter: boolean; toggleDevMeter: () => void
  backendMode: string | null
  decoder: Record<string, number> | null
  decoderCalibration: Record<string, number> | null
  commandComponents: Record<string, number> | null
  /** Authoritative threat position from the backend payload
   *  (world.threat); optimistic local value between spawn and echo. */
  threatPos: Vec3 | null
  /** Object counts for the toolbar: backend counts when supplied,
   *  optimistic local counts between mutation and echo. */
  counts: WorldCounts
  training: TrainingInfo
  /** origin 'local' = browser engine payload; 'backend' payloads are
   *  meta-only in browser-owned modes (never overwrite local state). */
  setTelemetry: (p: TickPayload, origin?: 'backend' | 'local') => void
  logEvent: (text: string) => void
  setConnection: (c: ConnectionState) => void
  setSource: (s: SourceMode) => void
  setControlMode: (m: ControlMode) => void
  setHealth: (h: BackendHealth | null) => void
  setPlacement: (m: PlacementMode) => void
  cancelPlacement: () => void
  placeAt: (point: Vec3) => void
  clearObjects: () => void
  addObstacle: () => void; removeObstacle: () => void
  triggerThreat: (at?: Vec3, viaPlacement?: boolean) => void; dropFood: () => void
  togglePause: () => void; resetFly: () => void
  setCamera: (m: CameraMode) => void; toggleLight: () => void
  setTraining: (patch: Partial<Pick<TrainingInfo, 'enabled' | 'speed'>>) => void
}

const initialLlm: LlmInfo = {
  status: 'offline',
  prompt_summary: '', sensory_injection: {},
  interpreted_intent: '', active_neurons: [], reasoning: '',
  latency_ms: 0, provenance: 'none',
}

/** ?dev=1 or ?fps=1 opens the fps/frame-time meter on load. */
function devMeterFromUrl(): boolean {
  if (typeof window === 'undefined') return false
  const q = new URLSearchParams(window.location.search)
  return q.get('dev') === '1' || q.get('fps') === '1'
}

const initialObstacles = defaultObstacles()
const initialFoods = defaultFoods()

let lastTelemetryPublishMs = 0

export const useSimStore = create<SimStore>((set, get) => ({
  tick: 0, seq: null, state: 'CRUISING',
  stableState: { shown: 'CRUISING', candidate: 'CRUISING', count: 0 },
  sensory: simRef.sim.sensory, motor: simRef.sim.motor, llm: initialLlm,
  events: [{ tick: 0, text: 't=0 | Outdoor mock simulation started', kind: 'state' }],
  obstacles: initialObstacles, foods: initialFoods,
  paused: false, cameraMode: 'chase', connection: 'connecting',
  source: 'auto', controlMode: 'connectome_rate', pathways: null, health: null,
  lightOn: true, threatActive: false, placement: 'none', showRays: true,
  showDevMeter: devMeterFromUrl(),
  backendMode: null, decoder: null,
  decoderCalibration: null, commandComponents: null,
  threatPos: null,
  counts: { foods: initialFoods.length, obstacles: initialObstacles.length },
  training: { ...trainingRef },
  logEvent: (text) => set(s => ({
    events: appendEvent(s.events, { tick: s.tick, text: `t=${s.tick} | ${text}`, kind: 'user' }),
  })),
  setTelemetry: (p, origin = 'backend') => {
    // 18 Hz backend → 10 Hz store publish. Urgent = urgent state,
    // LLM status/request change, or backend events. Skipped ticks
    // still drove the pose buffer in App; only HUD publish is capped.
    const cur = get()
    const urgent =
      p.state === 'EVADING' || p.state === 'LANDED' ||
      p.llm.status !== cur.llm.status ||
      p.llm.request_id !== cur.llm.request_id ||
      !!(p.events && p.events.length)
    const nowMs = performance.now()
    if (!shouldPublishTelemetry(lastTelemetryPublishMs, nowMs, urgent)) return
    lastTelemetryPublishMs = nowMs
    set(s => {
    const meta = {
      backendMode: origin === 'backend' ? (p.mode ?? s.backendMode) : s.backendMode,
      decoder: p.decoder ?? s.decoder,
      decoderCalibration: p.decoderCalibration ?? s.decoderCalibration,
      commandComponents: p.commandComponents ?? s.commandComponents,
    }
    // Browser-owned modes: the local engine is steering. Backend ticks
    // update meta only (mode label, decoder constants) — never the
    // local tick/state/sensors/motors/world, or reflex/MLP flatline
    // under a backend that is not driving them.
    if (origin === 'backend' && isBrowserOwnedMode(s.controlMode)) return meta
    // Dedupe state chatter only: flapping AVOIDING↔FORAGING used to
    // spam the log. User-action lines never count toward the dedupe
    // window, so a placement click cannot eat a state event (or the
    // reverse). Escapes/landings always log.
    const lastStateTick = s.events.find(e => e.kind === 'state')?.tick ?? -999
    const urgentState = p.state === 'EVADING' || p.state === 'LANDED'
    const changed = p.state !== s.state && (urgentState || p.tick - lastStateTick >= 25)
    let events = changed
      ? appendEvent(s.events, {
          tick: p.tick, kind: 'state',
          text: `t=${p.tick} | state → ${p.state}`,
        })
      : s.events
    if (origin === 'backend') {
      // Single-truth log: stale mock-start line dies on live connect.
      events = events.filter(e => !e.text.includes('Outdoor mock simulation started'))
      // LLM completion logged exactly once per request_id.
      if (p.llm.status === 'ok' && p.llm.request_id != null &&
          p.llm.request_id !== s.llm.request_id) {
        events = appendEvent(events, {
          tick: p.tick, kind: 'backend',
          text: `t=${p.tick} | LLM ${p.llm.kind ?? 'explain'} #${p.llm.request_id} done (${p.llm.latency_ms}ms${p.llm.grounding?.validated ? ', grounded' : ''})`,
        })
      }
    }
    if (origin === 'backend' && p.events?.length) {
      events = mergeBackendEvents(events, p.events)
    }
    const counts = p.world
      ? (p.world.counts ?? {
          foods: p.world.foods.length, obstacles: p.world.obstacles.length,
        })
      : s.counts
    return {
      tick: p.tick, seq: p.seq ?? s.seq, state: p.state,
      stableState: nextStableState(s.stableState, p.state),
      sensory: p.sensory, motor: p.motor,
      llm: p.llm, events, ...meta,
      training: p.training ? { ...p.training, history: [...p.training.history] } : s.training,
      pathways: p.pathways ? dedupePathways(p.pathways) : s.pathways,
      ...(p.world ? {
        obstacles: sameObstacles(s.obstacles, p.world.obstacles)
          ? s.obstacles : p.world.obstacles,
        foods: sameFoods(s.foods, p.world.foods) ? s.foods : p.world.foods,
        lightOn: p.world.light_on,
        threatActive: !!p.world.threat,
        threatPos: p.world.threat,
        counts: counts.foods === s.counts.foods &&
          counts.obstacles === s.counts.obstacles ? s.counts : counts,
      } : {}),
    }
    })
  },
  setConnection: (connection) => set({ connection }),
  setSource: (source) => {
    if (source === get().source) return
    set({ source })
    get().logEvent(`link source → ${source}`)
  },
  setControlMode: (controlMode) => {
    const prev = get().controlMode
    if (controlMode === prev) return
    sendMut({ type: 'set_mode', mode: controlMode })
    // Drop buffered backend poses either way: entering a browser-owned
    // mode the local sim takes over from the last synced pose; leaving
    // one, stale pre-switch ticks must not glide the fly backwards.
    poseBuffer.clear()
    placementGhostRef.point = null
    set({ controlMode, placement: 'none' })
    get().logEvent(
      `mode ${prev} → ${controlMode}` +
      (isBrowserOwnedMode(controlMode) ? ' (browser-owned, local engine steering)' : ''))
  },
  setHealth: (health) => set(s => ({
    health,
    backendMode: health?.mode ?? s.backendMode,
    decoder: health?.decoder ?? s.decoder,
  })),
  setPlacement: (placement) => {
    if (placement === 'none') placementGhostRef.point = null
    set({ placement })
  },
  toggleRays: () => set(s => ({ showRays: !s.showRays })),
  toggleDevMeter: () => set(s => ({ showDevMeter: !s.showDevMeter })),
  cancelPlacement: () => {
    const mode = get().placement
    if (mode === 'none') return
    placementGhostRef.point = null
    set({ placement: 'none' })
    get().logEvent(`placement cancelled (${mode})`)
  },
  placeAt: (point) => {
    const mode = get().placement
    if (mode === 'none') return
    // Ghost == landing: same resolver the preview used, no push-out
    // surprise. Clicking on the fly places on the fly, and says so.
    const ground = resolvePlacementPoint(point)
    placementGhostRef.point = null
    if (!ground) {
      set({ placement: 'none' })
      get().logEvent(`placement failed (${mode}): no terrain point`)
      return
    }
    const landing = placementLanding(mode, ground)
    if (mode === 'food') {
      const evicting = get().foods.length >= MAX_FOODS
      // Backend gets the ground point (it applies its own food lift);
      // local landing is lifted for rendering/odor.
      sendMut({ type: 'place_food', pos: ground })
      set(s => {
        const foods = [...s.foods.slice(-(MAX_FOODS - 1)), { id: nextId++, pos: landing }]
        return { foods, placement: 'none' as PlacementMode,
                 counts: { ...s.counts, foods: foods.length } }
      })
      get().logEvent(`placed food @ ${formatXZ(ground)}` +
        (evicting ? ` (oldest food removed, cap ${MAX_FOODS})` : ''))
    } else if (mode === 'obstacle') {
      if (get().obstacles.length >= MAX_OBSTACLES) {
        set({ placement: 'none' })
        get().logEvent(`obstacle cap reached (${MAX_OBSTACLES}) — clear objects first`)
        return
      }
      sendMut({ type: 'place_obstacle', pos: landing, kind: PLACED_OBSTACLE.kind })
      set(s => {
        const obstacles = [...s.obstacles, {
          id: nextId++, kind: PLACED_OBSTACLE.kind, pos: landing,
          radius: PLACED_OBSTACLE.radius, height: PLACED_OBSTACLE.height,
        }]
        return { obstacles, placement: 'none' as PlacementMode,
                 counts: { ...s.counts, obstacles: obstacles.length } }
      })
      get().logEvent(`placed obstacle (${PLACED_OBSTACLE.kind}) @ ${formatXZ(ground)}`)
    } else {
      set({ placement: 'none' })
      get().triggerThreat(landing, true)
    }
  },
  clearObjects: () => {
    const { foods, obstacles, threatActive } = get()
    sendMut({ type: 'clear_objects' })
    simRef.threatUntil = 0
    placementGhostRef.point = null
    set({
      foods: [], obstacles: [], threatActive: false, threatPos: null,
      placement: 'none', counts: { foods: 0, obstacles: 0 },
    })
    get().logEvent(
      `cleared objects (${foods.length} foods, ${obstacles.length} obstacles` +
      `${threatActive ? ', threat' : ''})`)
  },
  addObstacle: () => {
    if (get().obstacles.length >= MAX_OBSTACLES) {
      get().logEvent(`obstacle cap reached (${MAX_OBSTACLES}) — clear objects first`)
      return
    }
    const a = Math.random() * Math.PI * 2, r = 5 + Math.random() * 5
    const [x, , z] = pushOutXZ([Math.cos(a) * r, 0, Math.sin(a) * r], simRef.sim.pos, 4)
    const kinds: ObstacleKind[] = ['rock', 'bush', 'post', 'flower']
    const kind = kinds[nextId % kinds.length]
    const dims: Record<string, [number, number]> = { rock: [0.55, 0.55], bush: [0.65, 0.9], post: [0.11, 1.2], flower: [0.25, 0.5] }
    const [radius, height] = dims[kind]
    const pos: Vec3 = [x, terrainHeight(x, z), z]
    sendMut({ type: 'place_obstacle', pos, kind })
    set(s => {
      const obstacles = [...s.obstacles, { id: nextId++, kind, pos, radius, height }]
      return { obstacles, counts: { ...s.counts, obstacles: obstacles.length } }
    })
    get().logEvent(`added obstacle (${kind}) @ ${formatXZ(pos)}`)
  },
  removeObstacle: () => {
    const last = get().obstacles[get().obstacles.length - 1]
    if (!last) {
      get().logEvent('remove obstacle: none to remove')
      return
    }
    sendMut({ type: 'remove_obstacle' })
    set(s => {
      const obstacles = s.obstacles.slice(0, -1)
      return { obstacles, counts: { ...s.counts, obstacles: obstacles.length } }
    })
    get().logEvent(`removed obstacle (${last.kind}) @ ${formatXZ(last.pos)}`)
  },
  triggerThreat: (at, viaPlacement = false) => {
    const st = simRef.sim
    // Looming button: close ahead of the fly so looming crosses the
    // escape threshold as the swoop closes (~0.5 s), not decoration.
    const target: Vec3 = at ?? [
      st.pos[0] + Math.sin(st.heading) * 2.2,
      st.pos[1] + 0.4,
      st.pos[2] - Math.cos(st.heading) * 2.2,
    ]
    simRef.threatPos = [...target] as Vec3
    // Swoop entry close enough that looming rises promptly; the env
    // senses this current position, same point the mesh renders.
    simRef.threatFrom = [target[0] + 2.4, target[1] + 1.6, target[2] - 2.4]
    simRef.threatUntil = st.time + 3.2
    sendMut({ type: 'spawn_threat', pos: target })
    // Optimistic threatPos so the mesh is visible immediately in live
    // mode too; the backend payload then owns the position.
    set({ threatActive: true, threatPos: [...target] as Vec3 })
    get().logEvent(
      `${viaPlacement ? 'placed threat' : 'looming threat spawned'} @ ${formatXZ(target)}`)
  },
  dropFood: () => {
    const a = Math.random() * Math.PI * 2, r = 4.5 + Math.random() * 3.5
    const [x, , z] = pushOutXZ([Math.cos(a) * r, 0, Math.sin(a) * r], simRef.sim.pos, 3.5)
    const evicting = get().foods.length >= MAX_FOODS
    const pos: Vec3 = [x, terrainHeight(x, z) + 0.32, z]
    sendMut({ type: 'place_food', pos: [x, terrainHeight(x, z), z] })
    set(s => {
      const foods = [...s.foods.slice(-(MAX_FOODS - 1)), { id: nextId++, pos }]
      return { foods, counts: { ...s.counts, foods: foods.length } }
    })
    get().logEvent(`dropped food @ ${formatXZ(pos)}` +
      (evicting ? ` (oldest food removed, cap ${MAX_FOODS})` : ''))
  },
  togglePause: () => {
    const paused = !get().paused
    sendMut({ type: 'pause', paused })
    set({ paused })
    get().logEvent(paused ? 'paused' : 'resumed')
  },
  resetFly: () => {
    sendMut({ type: 'reset' })
    poseBuffer.clear()
    serverClock.reset()
    simRef.sim = createSim(11 + Math.floor(Math.random() * 1000))
    simRef.threatUntil = 0
    simRef.episodeTime = 0
    const { counts } = get()
    set({ threatActive: false, threatPos: null, llm: { ...initialLlm, status: get().llm.status === 'offline' ? 'offline' : 'idle' } })
    get().logEvent(
      `reset fly (objects kept: ${counts.foods} foods, ${counts.obstacles} obstacles)`)
  },
  setCamera: (cameraMode) => {
    if (cameraMode === get().cameraMode) return
    set({ cameraMode })
    get().logEvent(`camera → ${cameraMode}`)
  },
  toggleLight: () => {
    const on = !get().lightOn
    sendMut({ type: 'set_light', on })
    set({ lightOn: on })
    get().logEvent(on ? 'sun on' : 'sun low')
  },
  setTraining: (patch) => {
    Object.assign(trainingRef, patch)
    set(s => ({ training: { ...s.training, ...patch } }))
  },
}))

/**
 * The one threat position the mesh and sightline render.
 * Live connectome: backend payload position (world.threat), falling
 * back to the optimistic spawn point before the first echo.
 * Browser-owned / mock: the local swoop position the sensory env
 * senses — visual and looming source are the same point.
 * Null when no threat is active.
 */
export function currentThreatPos(): Vec3 | null {
  const s = useSimStore.getState()
  if (!s.threatActive) return null
  const backendDriving =
    (s.connection === 'connected' || s.connection === 'connectome-only') &&
    !isBrowserOwnedMode(s.controlMode)
  if (backendDriving) return s.threatPos ?? simRef.threatPos
  return simRef.threatFrom
}
