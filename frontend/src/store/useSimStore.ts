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
import type { GfExperimentState, HonestyInfo, ValidationRow } from '../sim/experiment'
import { IDLE_MISSION, type MissionId, type MissionState } from '../sim/mission'
export type { MissionId, MissionState }
import {
  IDLE_TRIAL, type CausalityTrace, type TrialKind, type TrialState,
} from '../sim/causality'
import { IDLE_LEARNING, type LearningState } from '../sim/learning'
import {
  CHALLENGES, neuronIdForWire,
  type ChallengeId, type GraphNode, type NeuronInspect, type ShuffleBench,
} from '../sim/lab'
export type { ChallengeId, GraphNode, NeuronInspect, ShuffleBench }
export type { LearningState }
export type { CausalityTrace, TrialKind, TrialState }
export type { GfExperimentState, HonestyInfo, ValidationRow }

export type { ControlMode, FlightState, Food, Motor, Obstacle, Sensory, Vec3 }
export type CameraMode = 'orbit' | 'chase' | 'pov'
export type PlacementMode = 'none' | 'food' | 'bitter' | 'obstacle' | 'threat'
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
  validation_panel?: ValidationRow[] | null
  honesty?: HonestyInfo | null
  /** Connectome Lab contract — optional until backend ships them. */
  pure_connectome?: boolean | null
  shuffle_bench?: ShuffleBench | null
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
  gfCut?: boolean
  mission?: MissionState
  causality?: CausalityTrace
  trial?: TrialState
  experiment?: GfExperimentState
  learning?: LearningState
  proboscisExtend?: number
  pathways?: Pathways
  pureConnectome?: boolean
  shuffleBench?: ShuffleBench
  neuronInspect?: NeuronInspect
  mode?: ControlMode
  motor_raw?: Record<string, number>
  world?: {
    obstacles: Obstacle[]; foods: Food[]; threat: Vec3 | null
    light_on: boolean; counts?: WorldCounts
  }
}
/** kind separates user actions (never deduped — one click, one line)
 *  from state-transition chatter (deduped) and backend echoes.
 *  seq = backend sequence when supplied; ord = local insertion order
 *  (same-tick tiebreak); epoch = reset generation, so post-reset
 *  t≈0 lines sort above the previous run instead of burying under it. */
export interface SimEvent {
  tick: number; text: string; kind?: 'user' | 'state' | 'backend'
  seq?: number; ord?: number; epoch?: number
}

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

/** Preserve experiment object identity across telemetry publishes
 *  when nothing changed, so the memoised GF card (and its spinner)
 *  does not re-render/flicker at publish rate while scrolling. */
export function sameExperiment(
  a: GfExperimentState, b: GfExperimentState | undefined,
): GfExperimentState {
  if (!b) return a
  if (a.status === b.status && a.error === b.error
      && (a.progress?.done ?? -1) === (b.progress?.done ?? -1)
      && (a.progress?.total ?? -1) === (b.progress?.total ?? -1)
      && ((a.result == null && b.result == null)
          || (a.result != null && b.result != null
              && a.result.summary.length === b.result.summary.length
              && a.result.trials.length === b.result.trials.length))) {
    return a
  }
  return b
}

let logOrd = 0
let lastBackendEventKey = ''
let logEpoch = 0
/** Newest backend tick seen (even on throttled publishes), so a user
 *  action logs at the tick it actually happened, not the last
 *  published HUD tick — a stale tick sorted the line out of order. */
let latestBackendTick = 0

/** Chronological order, newest first: reset epoch, then tick, then
 *  backend seq, then local insertion order. Stable for exact ties. */
export function sortEvents(events: SimEvent[]): SimEvent[] {
  return [...events].sort((a, b) =>
    (b.epoch ?? 0) - (a.epoch ?? 0) ||
    b.tick - a.tick ||
    (b.seq ?? -Infinity) - (a.seq ?? -Infinity) ||
    (b.ord ?? 0) - (a.ord ?? 0))
}

/** Insert one event in chronological position, capped. A late
 *  backend line with an older tick slots below newer lines instead
 *  of jumping on top (prepend-only was the out-of-order log). */
export function appendEvent(events: SimEvent[], ev: SimEvent): SimEvent[] {
  const stamped: SimEvent = {
    ...ev, ord: ev.ord ?? ++logOrd, epoch: ev.epoch ?? logEpoch,
  }
  return sortEvents([stamped, ...events]).slice(0, MAX_EVENTS)
}

/** Merge backend payload events, dropping exact tick+text echoes of
 *  lines already shown (the backend confirming a placement the user
 *  already logged must not double-log it). Order comes from
 *  sortEvents (tick/seq), never from arrival order. */
export function mergeBackendEvents(events: SimEvent[], incoming: SimEvent[]): SimEvent[] {
  let out = events
  for (const ev of incoming) {
    if (out.some(e => e.tick === ev.tick && e.text === ev.text)) continue
    out = appendEvent(out, { ...ev, kind: 'backend' })
  }
  return out
}

/**
 * Status pills derived truthfully from every signal, in priority
 * order: the tick payload's llm.status is primary (a PENDING/OK/IDLE
 * payload proves the LLM lane is up), last-known health is fallback
 * for provider naming/availability. A failed health poll (null) or a
 * mode switch must never degrade the pills to CONNECTOME-ONLY /
 * LLM OFFLINE while ticks say otherwise — that was the spiking-mode
 * pill bug (heavy ticks starved /health, null overwrote good health).
 */
export interface DerivedPills {
  connCls: string; connLabel: string
  llmCls: string; llmLabel: string; llmAvailable: boolean
}
export function derivePills(
  connection: ConnectionState, llm: LlmInfo, health: BackendHealth | null,
): DerivedPills {
  const healthAvailable = !!(health?.llm?.available ?? health?.ollama.available)
  const live = connection === 'connected' || connection === 'connectome-only'
  // Health availability only counts while the backend link is live;
  // stale health must not resurrect the LLM pill in mock fallback.
  const llmAvailable = llm.status !== 'offline' || (live && healthAvailable)
  const provider = health?.llm?.provider ?? health?.llm_provider ?? null
  const providerLabel = provider === 'inferway' ? 'LLM INFERWAY FREE LANE'
    : provider === 'ollama' ? 'LLM LOCAL OLLAMA'
    : provider ? `LLM ${provider.toUpperCase()}`
    : llmAvailable ? 'LLM' : 'LLM OFFLINE'
  // Payload says offline but health positively reports the lane up:
  // that is an idle lane awaiting an event, not an offline one.
  const statusLabel = llm.status === 'offline' && llmAvailable
    ? 'IDLE' : llm.status.toUpperCase()
  const conn = !live
    ? connection === 'connecting'
      ? { connCls: 'is-reconnecting', connLabel: 'RECONNECTING' }
      : { connCls: 'is-mock', connLabel: 'MOCK / BROWSER MLP' }
    : llmAvailable
      ? { connCls: 'is-live', connLabel: 'LIVE CONNECTOME' }
      : { connCls: 'is-connectome', connLabel: 'CONNECTOME-ONLY' }
  return {
    ...conn, llmAvailable,
    llmCls: llm.status === 'ok' ? 'is-live'
      : llmAvailable ? 'is-connectome' : '',
    llmLabel: `${providerLabel} · ${statusLabel}`,
  }
}

/**
 * Optimistic world reconciliation. A mutation (place/remove/clear/
 * drop/threat) updates lists+counts immediately; world echoes that
 * were already in flight still carry pre-mutation counts and used to
 * clobber the optimistic UI for a beat (the −Obs/Clear count lag /
 * resurrection). While a mutation is pending, a mismatching echo is
 * treated as stale and suppressed; the first echo matching the
 * expected counts/threat reconciles and clears the window. If no
 * matching echo arrives within PENDING_WORLD_MS the backend is
 * taken as truth again (mutation rejected server-side).
 */
export const PENDING_WORLD_MS = 3000
export interface PendingWorld {
  counts: WorldCounts; threatActive: boolean; expiresAtMs: number
}
let pendingWorld: PendingWorld | null = null
function markPendingWorld(counts: WorldCounts, threatActive: boolean): void {
  pendingWorld = {
    counts: { ...counts }, threatActive,
    expiresAtMs: performance.now() + PENDING_WORLD_MS,
  }
}
/** 'accept' = apply backend world; 'stale' = suppress this echo. */
export function reconcileWorldEcho(
  counts: WorldCounts, threatActive: boolean, nowMs: number,
): 'accept' | 'stale' {
  if (!pendingWorld) return 'accept'
  if (nowMs >= pendingWorld.expiresAtMs) { pendingWorld = null; return 'accept' }
  const matches = counts.foods === pendingWorld.counts.foods &&
    counts.obstacles === pendingWorld.counts.obstacles &&
    threatActive === pendingWorld.threatActive
  if (matches) { pendingWorld = null; return 'accept' }
  return 'stale'
}

/**
 * Reset guard: ticks already in flight when Reset is clicked carry
 * pre-reset tick/seq and must not resurrect the old run after the
 * immediate UI reset. The WebSocket is ordered, so the first
 * non-stale (post-reset) payload clears the guard; a time expiry
 * covers a backend that never echoes.
 */
export const RESET_GUARD_MS = 2500
let resetGuard: { preTick: number; preSeq: number | null; expiresAtMs: number } | null = null
export function isStalePreResetPayload(
  p: { tick: number; seq?: number }, nowMs: number = performance.now(),
): boolean {
  if (!resetGuard) return false
  if (nowMs >= resetGuard.expiresAtMs) { resetGuard = null; return false }
  // In-flight stale ticks carry seq just past the last seen one
  // (preSeq+1…), not ≤preSeq. Post-reset ticks are identified by
  // their restarted tick, whichever way seq behaves (reset to ~0
  // or monotonic), so tick proximity is the primary signal and
  // seq only bounds the in-flight window.
  const seqStale = p.seq === undefined || resetGuard.preSeq === null ||
    p.seq <= resetGuard.preSeq + 36
  return seqStale && p.tick >= resetGuard.preTick - 2
}
/** Gate for every backend payload (App pose path + store telemetry).
 *  Returns false for a stale pre-reset tick; the first accepted
 *  post-reset payload disarms the guard. */
export function acceptBackendPayload(p: { tick: number; seq?: number }): boolean {
  if (isStalePreResetPayload(p)) return false
  resetGuard = null
  return true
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
  gfCut: boolean
  experiment: GfExperimentState
  proboscisExtend: number
  mission: MissionState
  causality: CausalityTrace | null
  trial: TrialState
  learning: LearningState
  runLearning: () => void
  resetLearning: () => void
  /** Pure connectome: labelled interface term zeroed server-side. */
  pureConnectome: boolean
  togglePureConnectome: () => void
  shuffleBench: ShuffleBench | null
  selectedNeuron: GraphNode | null
  neuronInspect: NeuronInspect | null
  inspectPending: boolean
  silencedNeurons: Record<string, boolean>
  inspectNeuron: (node: GraphNode) => void
  setNeuronInspect: (n: NeuronInspect) => void
  toggleSilenceNeuron: (id: string) => void
  challenge: ChallengeId | null
  replaySeed: number | null
  /** Shared-link challenge waiting for the live backend. */
  pendingChallenge: { id: ChallengeId; seed: number | null } | null
  setReplay: (seed: number | null, scenario: ChallengeId | null) => void
  startChallenge: (id: ChallengeId, seed?: number | null) => void
  /** Fly moving on open: unpause locally + tell the backend. */
  ensureRunning: () => void
  /** Armed viewer trial: next scene click places this stimulus
   *  and the backend measures the outcome. Null = plain placement. */
  trialArm: TrialKind | null
  armTrial: (k: TrialKind | null) => void
  randomTrial: () => void
  stopTrial: () => void
  startMission: (m: MissionId | 'demo', seed?: number | null) => void
  stopMission: () => void
  toggleGfCut: () => void
  runGfExperiment: () => void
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
  gfCut: false, experiment: { status: 'idle', result: null, error: null },
  proboscisExtend: 0,
  mission: IDLE_MISSION,
  causality: null,
  trial: IDLE_TRIAL,
  learning: IDLE_LEARNING,
  trialArm: null,
  pureConnectome: false,
  shuffleBench: null,
  selectedNeuron: null,
  neuronInspect: null,
  inspectPending: false,
  silencedNeurons: {},
  challenge: null,
  replaySeed: null,
  pendingChallenge: null,
  showDevMeter: devMeterFromUrl(),
  backendMode: null, decoder: null,
  decoderCalibration: null, commandComponents: null,
  threatPos: null,
  counts: { foods: initialFoods.length, obstacles: initialObstacles.length },
  training: { ...trainingRef },
  logEvent: (text) => set(s => {
    // Stamp at the newest tick actually seen, not the last published
    // HUD tick (10 Hz cap) — a lagging stamp sorted user lines below
    // backend lines that happened before the click. Only when the
    // backend is live and plausibly the same run (HUD lag is a tick
    // or two; a far-ahead latest tick belongs to a previous run).
    const backendLive = s.connection === 'connected' ||
      s.connection === 'connectome-only'
    const tick = backendLive && latestBackendTick - s.tick <= 180
      ? Math.max(s.tick, latestBackendTick) : s.tick
    return {
      events: appendEvent(s.events, { tick, text: `t=${tick} | ${text}`, kind: 'user' }),
    }
  }),
  setTelemetry: (p, origin = 'backend') => {
    if (origin === 'backend') {
      if (!acceptBackendPayload(p)) return // stale pre-reset tick
      if (!isBrowserOwnedMode(get().controlMode)) {
        // Tick regression = backend restart / mode re-init: re-anchor
        // instead of stamping user lines at a previous run's tick.
        latestBackendTick = p.tick < latestBackendTick - 25
          ? p.tick : Math.max(latestBackendTick, p.tick)
      }
    }
    // 18 Hz backend → 10 Hz store publish. Urgent = urgent state,
    // LLM status/request change, or backend events. Skipped ticks
    // still drove the pose buffer in App; only HUD publish is capped.
    const cur = get()
    const urgent =
      // Local-engine payloads already arrive at 10 Hz (MockEngine)
      // and are the steering truth in browser-owned modes: a backend
      // meta publish must not throttle the local tick behind it.
      (origin === 'local' && isBrowserOwnedMode(cur.controlMode)) ||
      p.state === 'EVADING' || p.state === 'LANDED' ||
      p.llm.status !== cur.llm.status ||
      p.llm.request_id !== cur.llm.request_id ||
      (p.experiment != null && (p.experiment.status !== cur.experiment.status
        || (p.experiment.progress?.done ?? -1)
           !== (cur.experiment.progress?.done ?? -1))) ||
      (p.gfCut != null && p.gfCut !== cur.gfCut) ||
      (p.mission != null && (p.mission.phase !== cur.mission.phase
        || p.mission.stage !== cur.mission.stage
        || p.mission.mission !== cur.mission.mission)) ||
      (p.trial != null && p.trial.phase !== cur.trial.phase) ||
      (p.pureConnectome != null && p.pureConnectome !== cur.pureConnectome) ||
      p.neuronInspect != null ||
      // Pill truth: a non-offline payload while the connection pill
      // sits degraded must publish now, not at the next 10 Hz slot.
      (origin === 'backend' && cur.connection === 'connectome-only' &&
        p.llm.status !== 'offline') ||
      // Only NEW backend events are urgent. p.events is the full
      // bounded log riding every tick, so length>0 made every tick
      // urgent and defeated the 10 Hz publish cap entirely --
      // panel re-rendered at 18 Hz (scroll/spinner flicker).
      !!(p.events?.length
        && `${p.events[p.events.length - 1].tick}:${p.events[p.events.length - 1].text}`
           !== lastBackendEventKey)
    const nowMs = performance.now()
    if (!shouldPublishTelemetry(lastTelemetryPublishMs, nowMs, urgent)) return
    lastTelemetryPublishMs = nowMs
    if (p.events?.length) {
      const last = p.events[p.events.length - 1]
      lastBackendEventKey = `${last.tick}:${last.text}`
    }
    set(s => {
    // Pill truth from the payload itself: a backend tick reporting a
    // non-offline LLM proves the lane is up, whatever a starved
    // health poll last said. Upgrade immediately; never downgrade
    // on payload alone (health positively reporting unavailable +
    // payload offline is the only downgrade path, in setHealth).
    const connection: ConnectionState =
      origin === 'backend' && s.connection === 'connectome-only' &&
      p.llm.status !== 'offline' ? 'connected' : s.connection
    const meta = {
      backendMode: origin === 'backend' ? (p.mode ?? s.backendMode) : s.backendMode,
      decoder: p.decoder ?? s.decoder,
      decoderCalibration: p.decoderCalibration ?? s.decoderCalibration,
      commandComponents: p.commandComponents ?? s.commandComponents,
      gfCut: p.gfCut ?? s.gfCut,
      experiment: sameExperiment(s.experiment, p.experiment),
      proboscisExtend: p.proboscisExtend ?? s.proboscisExtend,
      mission: p.mission ?? s.mission,
      causality: p.causality ?? s.causality,
      trial: p.trial ?? s.trial,
      learning: p.learning ?? s.learning,
      pureConnectome: p.pureConnectome ?? s.pureConnectome,
      shuffleBench: p.shuffleBench ?? s.shuffleBench,
      neuronInspect: p.neuronInspect ?? s.neuronInspect,
      inspectPending: p.neuronInspect ? false : s.inspectPending,
      silencedNeurons: p.neuronInspect?.silenced != null
        ? { ...s.silencedNeurons,
            [p.neuronInspect.id]: p.neuronInspect.silenced }
        : s.silencedNeurons,
      connection,
    }
    // Browser-owned modes: the local engine is steering. Backend ticks
    // update meta only (mode label, decoder constants, LLM truth) —
    // never the local tick/state/sensors/motors/world, or reflex/MLP
    // flatline under a backend that is not driving them. LLM info is
    // backend-owned even here, or the pill freezes at whatever the
    // local engine last fabricated ('offline').
    if (origin === 'backend' && isBrowserOwnedMode(s.controlMode)) {
      return { ...meta, llm: p.llm }
    }
    // Dedupe state chatter only: flapping AVOIDING↔FORAGING used to
    // spam the log. User-action lines never count toward the dedupe
    // window, so a placement click cannot eat a state event (or the
    // reverse). Escapes/landings always log.
    const lastStateTick = s.events.find(
      e => e.kind === 'state' && (e.epoch ?? 0) === logEpoch)?.tick ?? -999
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
    // Stale in-flight echo vs optimistic mutation: suppress the
    // world slice (lists/counts/threat) until an echo matches the
    // expected post-mutation counts, or the window expires.
    const worldStale = !!p.world && origin === 'backend' &&
      reconcileWorldEcho(counts, !!p.world.threat, nowMs) === 'stale'
    // LLM truth ownership: backend payloads own it; local-engine
    // payloads only own it when no backend link is live (their
    // hardcoded 'offline' must not flap the pill in browser-owned
    // modes while the backend LLM is pending/ok).
    const backendLive = s.connection === 'connected' ||
      s.connection === 'connectome-only'
    return {
      tick: p.tick, seq: p.seq ?? s.seq, state: p.state,
      stableState: nextStableState(s.stableState, p.state),
      sensory: p.sensory, motor: p.motor,
      llm: origin === 'local' && backendLive ? s.llm : p.llm,
      events, ...meta,
      training: p.training ? { ...p.training, history: [...p.training.history] } : s.training,
      pathways: p.pathways ? dedupePathways(p.pathways) : s.pathways,
      ...(p.world ? (worldStale ? {
        // Keep optimistic lists/counts/threat; light is not part of
        // the mutation, so its echo is still truthful.
        lightOn: p.world.light_on,
      } : {
        obstacles: sameObstacles(s.obstacles, p.world.obstacles)
          ? s.obstacles : p.world.obstacles,
        foods: sameFoods(s.foods, p.world.foods) ? s.foods : p.world.foods,
        lightOn: p.world.light_on,
        threatActive: !!p.world.threat,
        threatPos: p.world.threat,
        counts: counts.foods === s.counts.foods &&
          counts.obstacles === s.counts.obstacles ? s.counts : counts,
      }) : {}),
    }
    })
  },
  setConnection: (connection) => set(s => {
    // Last line of pill defence: a health-derived 'connectome-only'
    // must not override positive LLM evidence already in hand
    // (payload status or last-known health availability).
    if (connection === 'connectome-only' &&
        (s.llm.status !== 'offline' ||
         s.health?.llm?.available || s.health?.ollama.available)) {
      return { connection: 'connected' as ConnectionState }
    }
    return { connection }
  }),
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
    // A mode switch says nothing about LLM availability: llm and
    // connection carry over untouched, and the next tick publishes
    // immediately so mode/tick/pills re-sync without a 10 Hz wait.
    lastTelemetryPublishMs = 0
    set({ controlMode, placement: 'none' })
    get().logEvent(
      `mode ${prev} → ${controlMode}` +
      (isBrowserOwnedMode(controlMode) ? ' (browser-owned, local engine steering)' : ''))
  },
  setHealth: (health) => set(s => {
    // A failed/timed-out poll is absence of evidence, not evidence
    // of absence: keep last-known health verbatim. Null overwriting
    // good health was what flipped pills to LLM OFFLINE in spiking
    // mode, where heavy ticks starve /health past its timeout.
    if (!health) return s.health ? {} : { health: null }
    const available = !!(health.llm?.available ?? health.ollama.available)
    // Downgrade only on positive evidence from both signals:
    // health says unavailable AND the tick payload says offline.
    const connection: ConnectionState =
      s.connection === 'connectome-only' && available ? 'connected'
      : s.connection === 'connected' && !available &&
        s.llm.status === 'offline' ? 'connectome-only'
      : s.connection
    return {
      health, connection,
      backendMode: health.mode ?? s.backendMode,
      decoder: health.decoder ?? s.decoder,
      pureConnectome: health.pure_connectome ?? s.pureConnectome,
      shuffleBench: health.shuffle_bench ?? s.shuffleBench,
    }
  }),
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
    const landing = placementLanding(mode === 'bitter' ? 'food' : mode, ground)
    const trialArm = get().trialArm
    if (trialArm) {
      // Viewer-placed trial: backend places the exact stimulus
      // (threats unclamped) and measures outcome. Optimistic local
      // object mirrors it so the scene shows it before the echo;
      // counts reconcile via the pending-world window.
      const kind = trialArm
      sendMut({ type: 'start_trial', kind,
                pos: kind === 'threat' ? landing : ground })
      set({ placement: 'none', trialArm: null, paused: false })
      if (kind === 'food' || kind === 'bitter') {
        const fk: 'sugar' | 'bitter' = kind === 'bitter' ? 'bitter' : 'sugar'
        set(s => {
          const foods = [...s.foods.slice(-(MAX_FOODS - 1)),
            { id: nextId++, pos: landing, kind: fk }]
          return { foods, counts: { ...s.counts, foods: foods.length } }
        })
        markPendingWorld(get().counts, get().threatActive)
      } else if (kind === 'obstacle') {
        set(s => {
          const obstacles = [...s.obstacles, {
            id: nextId++, kind: PLACED_OBSTACLE.kind, pos: landing,
            radius: PLACED_OBSTACLE.radius, height: PLACED_OBSTACLE.height,
          }]
          return { obstacles,
                   counts: { ...s.counts, obstacles: obstacles.length } }
        })
        markPendingWorld(get().counts, get().threatActive)
      } else {
        set({ threatActive: true, threatPos: [...landing] as Vec3 })
        markPendingWorld(get().counts, true)
      }
      get().logEvent(`viewer trial placed: ${kind} @ ${formatXZ(ground)}`)
      return
    }
    if (mode === 'food' || mode === 'bitter') {
      const kind: 'sugar' | 'bitter' = mode === 'bitter' ? 'bitter' : 'sugar'
      const evicting = get().foods.length >= MAX_FOODS
      // Backend gets the ground point (it applies its own food lift);
      // local landing is lifted for rendering/odor.
      sendMut({ type: 'place_food', pos: ground, kind })
      set(s => {
        const foods = [...s.foods.slice(-(MAX_FOODS - 1)), { id: nextId++, pos: landing, kind }]
        return { foods, placement: 'none' as PlacementMode,
                 counts: { ...s.counts, foods: foods.length } }
      })
      markPendingWorld(get().counts, get().threatActive)
      get().logEvent(`placed ${kind === 'bitter' ? 'bitter' : 'food'} @ ${formatXZ(ground)}` +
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
      markPendingWorld(get().counts, get().threatActive)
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
    markPendingWorld({ foods: 0, obstacles: 0 }, false)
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
    markPendingWorld(get().counts, get().threatActive)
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
    markPendingWorld(get().counts, get().threatActive)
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
    markPendingWorld(get().counts, true)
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
    markPendingWorld(get().counts, get().threatActive)
    get().logEvent(`dropped food @ ${formatXZ(pos)}` +
      (evicting ? ` (oldest food removed, cap ${MAX_FOODS})` : ''))
  },
  toggleGfCut: () => {
    const cut = !get().gfCut
    sendMut({ type: 'set_gf_cut', cut })
    set({ gfCut: cut })
    get().logEvent(cut
      ? 'giant fiber CUT (DNp01 zeroed; interface unchanged)'
      : 'giant fiber restored (DNp01 intact)')
  },
  runGfExperiment: () => {
    if (get().experiment.status === 'running') return
    sendMut({ type: 'run_gf_experiment', trials_per_cell: 6 })
    set({ experiment: { status: 'running', result: null, error: null,
      progress: { done: 0, total: 60 } } })
    get().logEvent('giant-fiber experiment started (intact vs cut)')
  },
  startMission: (mission, seed) => {
    // Backend owns mission state/scoring; local click only sends
    // the mutation. In browser fallback there is no mission engine,
    // and the HUD says so instead of faking one locally. Seed rides
    // along for share-link replay; older backends ignore it.
    sendMut({ type: 'start_mission', mission,
              ...(seed != null ? { seed } : {}) })
    placementGhostRef.point = null
    set({ placement: 'none', paused: false })
    get().logEvent(mission === 'demo'
      ? 'guided tour started (scripted stimuli, live steering)'
      : `guided tour: ${mission}`)
  },
  stopMission: () => {
    sendMut({ type: 'stop_mission' })
    set({ mission: IDLE_MISSION })
    get().logEvent('guided tour stopped')
  },
  armTrial: (kind) => {
    if (!kind) {
      placementGhostRef.point = null
      set({ trialArm: null, placement: 'none' })
      return
    }
    // Arm placement with the matching scene tool; the click then
    // starts a measured trial instead of a plain placement.
    const placement: PlacementMode =
      kind === 'food' ? 'food' : kind
    set({ trialArm: kind, placement })
    get().logEvent(`trial armed: click anywhere to place ${kind}`)
  },
  randomTrial: () => {
    sendMut({ type: 'random_trial' })
    placementGhostRef.point = null
    set({ placement: 'none', trialArm: null, paused: false })
    get().logEvent('randomised trial requested (server picks kind/place)')
  },
  runLearning: () => {
    sendMut({ type: 'run_learning', trials: 20, extinction: 6 })
    get().logEvent('conditioning run: odor A rewarded, B unrewarded, then extinction (modelled plasticity)')
  },
  resetLearning: () => {
    sendMut({ type: 'reset_learning' })
    set({ learning: IDLE_LEARNING })
    get().logEvent('associative memory reset')
  },
  stopTrial: () => {
    sendMut({ type: 'stop_trial' })
    set({ trial: IDLE_TRIAL, trialArm: null })
    get().logEvent('trial stopped')
  },
  togglePureConnectome: () => {
    const value = !get().pureConnectome
    sendMut({ type: 'set_pure_connectome', value })
    set({ pureConnectome: value })
    get().logEvent(value
      ? 'PURE CONNECTOME on — labelled interface term zeroed (connectome only)'
      : 'pure connectome off — interface term restored')
  },
  inspectNeuron: (node) => {
    sendMut({ type: 'inspect_neuron', id: neuronIdForWire(node.id) })
    set({ selectedNeuron: node, inspectPending: true,
          neuronInspect: get().neuronInspect?.id === node.id
            ? get().neuronInspect : null })
    setTimeout(() => {
      if (get().selectedNeuron?.id === node.id && get().inspectPending) {
        set({ inspectPending: false })
      }
    }, 6000)
  },
  setNeuronInspect: (neuronInspect) => set(s => ({
    neuronInspect, inspectPending: false,
    silencedNeurons: neuronInspect.silenced != null
      ? { ...s.silencedNeurons, [neuronInspect.id]: neuronInspect.silenced }
      : s.silencedNeurons,
  })),
  toggleSilenceNeuron: (id) => {
    const silenced = !get().silencedNeurons[id]
    sendMut({ type: 'silence_neuron', id: neuronIdForWire(id), silenced })
    set(s => ({ silencedNeurons: { ...s.silencedNeurons, [id]: silenced } }))
    get().logEvent(silenced ? `silenced neuron ${id}` : `unsilenced neuron ${id}`)
    // Re-inspect so type/activity/inputs reflect the silenced state.
    const node = get().selectedNeuron
    if (node && node.id === id) get().inspectNeuron(node)
  },
  setReplay: (seed, scenario) => set({
    replaySeed: seed,
    challenge: scenario ?? get().challenge,
    pendingChallenge: scenario ? { id: scenario, seed } : null,
  }),
  startChallenge: (id, seed) => {
    const def = CHALLENGES.find(c => c.id === id)
    if (!def) return
    const useSeed = seed ?? get().replaySeed
      ?? Math.floor(Math.random() * 1_000_000)
    set({ challenge: id, replaySeed: useSeed, pendingChallenge: null })
    // Reflect seed+scenario in the URL so the address bar itself is
    // the shareable replay link (no reload).
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href)
      url.searchParams.set('seed', String(useSeed))
      url.searchParams.set('scenario', id)
      window.history.replaceState(null, '', url.toString())
    }
    get().ensureRunning()
    get().startMission(def.mission, useSeed)
    if (id === 'conflict') {
      // Food choice + threat: spawn the looming threat over the
      // choice mission (existing spawn_threat control).
      get().triggerThreat()
    }
    get().logEvent(`challenge started: ${def.label} (seed ${useSeed})`)
  },
  ensureRunning: () => {
    if (get().paused) set({ paused: false })
    sendMut({ type: 'pause', paused: false })
  },
  togglePause: () => {
    const paused = !get().paused
    sendMut({ type: 'pause', paused })
    set({ paused })
    get().logEvent(paused ? 'paused' : 'resumed')
  },
  resetFly: () => {
    const pre = get()
    sendMut({ type: 'reset' })
    poseBuffer.clear()
    // Keep the pre-reset seq as the buffer's high-water mark so a
    // stale in-flight pose is discarded, while a post-reset seq
    // regression still snaps (buffer's restart rule).
    if (pre.seq !== null) poseBuffer.lastSeq = pre.seq
    serverClock.reset()
    simRef.sim = createSim(11 + Math.floor(Math.random() * 1000))
    simRef.threatUntil = 0
    simRef.episodeTime = 0
    placementGhostRef.point = null
    pendingWorld = null
    // Arm the stale-tick guard only when a backend is driving;
    // in mock/browser-owned mode the local reset is already truth.
    const backendDriving =
      (pre.connection === 'connected' || pre.connection === 'connectome-only') &&
      !isBrowserOwnedMode(pre.controlMode)
    resetGuard = backendDriving
      ? { preTick: Math.max(pre.tick, latestBackendTick), preSeq: pre.seq,
          expiresAtMs: performance.now() + RESET_GUARD_MS }
      : null
    logEpoch += 1
    latestBackendTick = 0
    lastTelemetryPublishMs = 0 // first post-reset tick publishes at once
    // Immediate UI truth in the same click — tick/seq/state/sensors
    // must not sit at pre-reset values until the backend echo (the
    // delayed-feedback + seq-not-reset defect). Objects are kept,
    // so counts/lists carry over; LLM availability is unchanged by
    // a fly reset, only any in-flight request is abandoned to idle.
    const st = simRef.sim
    visualPoseRef.pos = [...st.pos] as Vec3
    visualPoseRef.vel = [...st.vel] as Vec3
    visualPoseRef.heading = st.heading
    visualPoseRef.pitch = st.pitch
    visualPoseRef.roll = st.roll
    visualPoseRef.quat = quatFromPose(st.heading, st.pitch, st.roll)
    visualPoseRef.wingSpeed = st.wing_speed
    visualPoseRef.landed = false
    visualPoseRef.mode = 'hold'
    visualPoseRef.bufferDepth = 0
    visualPoseRef.tickAgeMs = 0
    visualPoseRef.seq = null
    visualPoseRef.snapCounter += 1
    set({
      tick: 0, seq: null, state: 'CRUISING',
      stableState: { shown: 'CRUISING', candidate: 'CRUISING', count: 0 },
      sensory: st.sensory, motor: st.motor,
      threatActive: false, threatPos: null, placement: 'none',
      mission: IDLE_MISSION,
      trial: IDLE_TRIAL, trialArm: null,
      llm: { ...initialLlm,
        status: pre.llm.status === 'offline' ? 'offline' : 'idle' },
    })
    get().logEvent(
      `reset fly (objects kept: ${pre.counts.foods} foods, ${pre.counts.obstacles} obstacles)`)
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
