import type {
  BackendHealth, ConnectionState, ControlMode, FlightState, Pathways,
  SimEvent, SourceMode, TickPayload, WorldCounts,
} from '../store/useSimStore'
import type { Food, Obstacle, ObstacleKind, Vec3 } from '../sim/engine'
import { parseMission } from '../sim/mission'
import { parseCausality, parseTrial } from '../sim/causality'
import { parseLearning } from '../sim/learning'
import {
  parseNeuronInspect, parsePureConnectome, parseShuffleBench,
  type NeuronInspect,
} from '../sim/lab'

// Hosted path: set VITE_API_BASE_URL=https://<render-host> and
// VITE_WS_BASE_URL=wss://<render-host> in Vercel env. Legacy
// VITE_API_URL / VITE_WS_URL still honoured. No keys ever go in
// frontend env -- the Inferway key lives only on the backend host.
const apiUrl = (import.meta.env.VITE_API_BASE_URL as string | undefined)
  ?? (import.meta.env.VITE_API_URL as string | undefined)
  ?? 'http://localhost:8000'
const wsBase = (import.meta.env.VITE_WS_BASE_URL as string | undefined)
  ?? (import.meta.env.VITE_WS_URL as string | undefined)
export const wsUrl = wsBase
  ? wsBase.replace(/\/$/, '') + (wsBase.replace(/\/$/, '').endsWith('/ws') ? '' : '/ws')
  : apiUrl.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws'

const STATE_MAP: Record<string, FlightState> = {
  CRUISING: 'CRUISING', AVOIDING: 'AVOIDING', EVADING: 'EVADING',
  FORAGING: 'FORAGING', LANDED: 'LANDED', FEEDING: 'LANDED',
  APPROACHING: 'FORAGING', ESCAPING: 'EVADING', HOVERING: 'CRUISING',
}

const numOrUndef = (x: unknown): number | undefined =>
  (typeof x === 'number' && Number.isFinite(x) ? x : undefined)

/** First finite number among alias keys (backend field names are
 *  evolving in Phase 0/1; missing fields must never break the client). */
function pickNum(obj: Record<string, any> | undefined, keys: string[]): number | undefined {
  if (!obj || typeof obj !== 'object') return undefined
  for (const k of keys) {
    const v = numOrUndef(obj[k])
    if (v !== undefined) return v
  }
  return undefined
}

/** Server timestamp in ms from any plausible field/unit. Values that
 *  look like epoch seconds are scaled; monotonic ms pass through —
 *  only spacing matters, the epoch is re-anchored client-side. */
export function pickServerTimeMs(p: Record<string, any>): number | undefined {
  const ms = pickNum(p, [
    'server_time_ms', 'server_timestamp_ms', 'timestamp_ms', 'ts_ms',
    'server_ts_ms', 'time_ms', 'serverTimeMs',
  ])
  if (ms !== undefined) return ms
  // Current backend shape: server_time is an OBJECT
  // {wall_unix, monotonic_s}. The numeric-only read returned
  // undefined, so PoseBuffer fell back to client RECEIVE time and
  // bursty WS delivery compressed 55 ms ticks into ~0 ms spacing --
  // the fly visually teleported. monotonic_s gives true tick
  // spacing; ServerClockMapper anchors its epoch client-side.
  const st = p.server_time
  if (st && typeof st === 'object') {
    const mono = pickNum(st, ['monotonic_s', 'monotonic', 'mono_s'])
    if (mono !== undefined) return mono * 1000
    const wall = pickNum(st, ['wall_unix', 'wall_s', 'unix_s'])
    if (wall !== undefined) return wall > 1e11 ? wall : wall * 1000
  }
  const sec = pickNum(p, ['server_time', 'server_timestamp', 'timestamp', 'ts'])
  if (sec === undefined) return undefined
  // Epoch seconds are ~1.7e9; epoch ms ~1.7e12; monotonic s are small.
  return sec > 1e11 ? sec : sec * 1000
}

/** Decoder filter constants: flat numeric record, or null/absent. */
export function pickDecoder(obj: Record<string, any> | undefined): Record<string, number> | undefined {
  if (!obj || typeof obj !== 'object') return undefined
  for (const k of ['decoder', 'decoder_filter', 'motor_filter', 'filter', 'decoder_constants']) {
    const v = obj[k]
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      const out: Record<string, number> = {}
      for (const [key, val] of Object.entries(v)) {
        const n = numOrUndef(val)
        if (n !== undefined) out[key] = n
      }
      if (Object.keys(out).length > 0) return out
    }
  }
  return undefined
}

/** Flatten a numeric record, one nesting level deep (prefix_key).
 *  Calibration gains / command components arrive in evolving shapes;
 *  non-numeric leaves are dropped, never crash the tick. */
export function pickNumericRecord(obj: unknown): Record<string, number> | undefined {
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return undefined
  const out: Record<string, number> = {}
  for (const [key, val] of Object.entries(obj as Record<string, unknown>)) {
    const n = numOrUndef(val)
    if (n !== undefined) { out[key] = n; continue }
    if (val && typeof val === 'object' && !Array.isArray(val)) {
      for (const [k2, v2] of Object.entries(val as Record<string, unknown>)) {
        const n2 = numOrUndef(v2)
        if (n2 !== undefined) out[`${key}_${k2}`] = n2
      }
    }
  }
  return Object.keys(out).length > 0 ? out : undefined
}

/** Decoder calibration gains (interface gain, not biology), wherever
 *  the backend nests them. */
export function pickCalibration(p: Record<string, any>): Record<string, number> | undefined {
  return pickNumericRecord(p.decoder_calibration)
    ?? pickNumericRecord(p.calibration)
    ?? pickNumericRecord(p.decoder?.calibration)
    ?? pickNumericRecord(p.decoder_filter?.calibration)
}

/** Per-action command components (population-decoder contributions). */
export function pickCommandComponents(p: Record<string, any>): Record<string, number> | undefined {
  return pickNumericRecord(p.command_components)
    ?? pickNumericRecord(p.motor_components)
    ?? pickNumericRecord(p.command?.components)
    ?? pickNumericRecord(p.motor?.command_components)
    ?? pickNumericRecord(p.command)
}

/** Backend event lines: strings or {tick, text|message} objects. */
export function pickEvents(p: Record<string, any>, fallbackTick: number): SimEvent[] | undefined {
  const raw = p.events ?? p.event_log
  if (!Array.isArray(raw)) return undefined
  const out: SimEvent[] = []
  for (const e of raw) {
    if (typeof e === 'string' && e.trim()) {
      out.push({ tick: fallbackTick, text: e })
    } else if (e && typeof e === 'object') {
      const text = typeof e.text === 'string' ? e.text
        : typeof e.message === 'string' ? e.message : ''
      if (!text.trim()) continue
      const tick = numOrUndef(e.tick) ?? fallbackTick
      out.push({
        tick, seq: numOrUndef(e.seq) ?? numOrUndef(e.sequence),
        text: text.startsWith('t=') ? text : `t=${tick} | ${text}`,
      })
    }
  }
  return out.length > 0 ? out : undefined
}

/** World object counts from world.counts or payload-level counts. */
export function pickCounts(p: Record<string, any>): WorldCounts | undefined {
  const c = (p.world?.counts ?? p.counts) as Record<string, any> | undefined
  if (!c || typeof c !== 'object') return undefined
  const foods = pickNum(c, ['foods', 'food', 'food_count'])
  const obstacles = pickNum(c, ['obstacles', 'obstacle', 'obstacle_count'])
  if (foods === undefined && obstacles === undefined) return undefined
  return { foods: foods ?? 0, obstacles: obstacles ?? 0 }
}

const OBSTACLE_KINDS: ObstacleKind[] = ['rock', 'post', 'bush', 'tree', 'branch', 'flower']

/** Validate + normalise a backend tick. Unknown fields tolerated;
 *  missing sensory channels default to 0 rather than crashing. */
export function normalizePayload(v: unknown): TickPayload | null {
  if (!v || typeof v !== 'object') return null
  const p = v as Record<string, any>
  if (typeof p.tick !== 'number' || !p.fly || !p.sensory || !p.motor || !p.llm) return null
  const num = (x: unknown, d = 0) => (typeof x === 'number' && Number.isFinite(x) ? x : d)
  const vec = (x: unknown): [number, number, number] =>
    Array.isArray(x) && x.length === 3 ? [num(x[0]), num(x[1]), num(x[2])] : [0, 0, 0]
  const pathways: Pathways | undefined =
    p.pathways && Array.isArray(p.pathways.nodes) && Array.isArray(p.pathways.edges)
      ? p.pathways : undefined
  const world = p.world && Array.isArray(p.world.obstacles) && Array.isArray(p.world.foods)
    ? {
        obstacles: (p.world.obstacles as any[])
          .filter(o => o && Array.isArray(o.pos))
          .map((o, i): Obstacle => ({
            id: num(o.id, 10000 + i),
            kind: OBSTACLE_KINDS.includes(o.kind) ? o.kind : 'rock',
            pos: vec(o.pos) as Vec3,
            radius: num(o.radius, 0.5), height: num(o.height, 0.5),
          })),
        foods: (p.world.foods as any[])
          .filter(f => f && Array.isArray(f.pos))
          .map((f, i): Food => ({ id: num(f.id, 20000 + i), pos: vec(f.pos) as Vec3,
            kind: f.kind === 'bitter' ? 'bitter' : 'sugar' })),
        threat: Array.isArray(p.world.threat) ? vec(p.world.threat) as Vec3 : null,
        movingDot: Array.isArray(p.world.moving_dot)
          ? vec(p.world.moving_dot) as Vec3 : null,
        light_on: p.world.light_on !== false,
        counts: pickCounts(p),
      }
    : undefined
  return {
    tick: p.tick,
    seq: pickNum(p, ['seq', 'sequence', 'seq_no']),
    serverTimeMs: pickServerTimeMs(p),
    decoder: pickDecoder(p),
    decoderCalibration: pickCalibration(p),
    commandComponents: pickCommandComponents(p),
    events: pickEvents(p, p.tick),
    fly: { pos: vec(p.fly.pos), vel: vec(p.fly.vel), rot: vec(p.fly.rot), wing_speed: num(p.fly.wing_speed, 1) },
    sensory: {
      vision_left: num(p.sensory.vision_left), vision_center: num(p.sensory.vision_center),
      vision_right: num(p.sensory.vision_right), looming: num(p.sensory.looming),
      odor_left: num(p.sensory.odor_left, num(p.sensory.odor) / 2),
      odor_right: num(p.sensory.odor_right, num(p.sensory.odor) / 2),
      odor: num(p.sensory.odor), ground: num(p.sensory.ground), light: num(p.sensory.light, 0.85),
      taste_sweet: num(p.sensory.taste_sweet), taste_bitter: num(p.sensory.taste_bitter),
      feeding: num(p.sensory.feeding),
      ray_distances: Array.isArray(p.sensory.ray_distances)
        ? p.sensory.ray_distances.map((d: unknown) => (d === null ? Infinity : num(d, Infinity))) : [],
    },
    motor: {
      left_turn: num(p.motor.left_turn), right_turn: num(p.motor.right_turn),
      thrust: num(p.motor.thrust), escape: num(p.motor.escape),
      climb: num(p.motor.climb), dive: num(p.motor.dive), pitch: num(p.motor.pitch),
    },
    state: STATE_MAP[String(p.state)] ?? 'CRUISING',
    llm: {
      status: ['offline', 'idle', 'pending', 'ok'].includes(p.llm.status) ? p.llm.status : 'offline',
      prompt_summary: String(p.llm.prompt_summary ?? ''),
      sensory_injection: (p.llm.sensory_injection && typeof p.llm.sensory_injection === 'object')
        ? p.llm.sensory_injection : {},
      interpreted_intent: String(p.llm.interpreted_intent ?? p.llm.reasoning ?? ''),
      active_neurons: Array.isArray(p.llm.active_neurons) ? p.llm.active_neurons.map(String) : [],
      reasoning: String(p.llm.reasoning ?? ''),
      latency_ms: num(p.llm.latency_ms),
      provenance: String(p.llm.provenance ?? 'none'),
      // Phase 3 grounding fields: dropping these broke the pending
      // elapsed timer and once-per-request completion logging, and
      // left the pill with nothing but a bare PENDING to show.
      request_id: numOrUndef(p.llm.request_id),
      kind: typeof p.llm.kind === 'string' ? p.llm.kind : undefined,
      pending_since_ms: numOrUndef(p.llm.pending_since_ms) ?? null,
      grounding: p.llm.grounding && typeof p.llm.grounding === 'object'
        ? {
            validated: !!p.llm.grounding.validated,
            rejected_numbers: Array.isArray(p.llm.grounding.rejected_numbers)
              ? p.llm.grounding.rejected_numbers.map(String) : [],
            snapshot_tick: numOrUndef(p.llm.grounding.snapshot_tick) ?? null,
          }
        : null,
    },
    training: p.training && typeof p.training === 'object' ? p.training : undefined,
    gfCut: typeof p.gf_cut === 'boolean' ? p.gf_cut : undefined,
    mission: parseMission(p.mission),
    causality: parseCausality(p.causality),
    trial: parseTrial(p.trial),
    learning: parseLearning(p.learning),
    experiment: p.experiment && typeof p.experiment === 'object'
      && ['idle', 'running', 'done', 'error'].includes(p.experiment.status)
      ? p.experiment : undefined,
    proboscisExtend: num(p.commands?.proboscis_extend),
    pureConnectome: parsePureConnectome(p),
    shuffleBench: parseShuffleBench(p.shuffle_bench ?? p.shuffleBench),
    neuronInspect: parseNeuronInspect(p.neuron_inspect ?? p.neuronInspect),
    pathways,
    mode: (['connectome_rate', 'connectome_spiking', 'evolved_mlp', 'reflex_baseline']
      .includes(p.mode) ? p.mode : undefined) as ControlMode | undefined,
    motor_raw: p.motor_raw && typeof p.motor_raw === 'object' ? p.motor_raw : undefined,
    world,
  }
}

/** Normalise /health defensively: Phase 0 fields (tick_ms, decoder
 *  constants, ollama host, warnings, mode) are optional. */
export function parseHealth(h: any): BackendHealth {
  const obj = (h && typeof h === 'object') ? h : {}
  return {
    llm_status: String(obj.llm_status ?? 'connectome-only'),
    connectome: obj.connectome ?? null,
    ollama: {
      available: !!(obj.llm?.available ?? obj.ollama?.available),
      model: typeof (obj.llm?.model ?? obj.ollama?.model) === 'string'
        ? (obj.llm?.model ?? obj.ollama?.model) : null,
      host: typeof (obj.llm?.host ?? obj.ollama?.host) === 'string'
        ? (obj.llm?.host ?? obj.ollama?.host) : null,
    },
    llm_provider: typeof (obj.llm_provider ?? obj.llm?.provider) === 'string'
      ? (obj.llm_provider ?? obj.llm?.provider) : null,
    llm: obj.llm && typeof obj.llm === 'object' ? {
      provider: typeof obj.llm.provider === 'string' ? obj.llm.provider : null,
      available: !!obj.llm.available,
      model: typeof obj.llm.model === 'string' ? obj.llm.model : null,
      host: typeof obj.llm.host === 'string' ? obj.llm.host : null,
    } : null,
    mode: typeof obj.mode === 'string' ? obj.mode
      : typeof obj.backend_mode === 'string' ? obj.backend_mode : null,
    tick_hz: pickNum(obj, ['tick_hz', 'tick_rate_hz']) ?? null,
    tick_ms: pickNum(obj, ['tick_ms', 'tick_duration_ms', 'tick_compute_ms'])
      ?? pickNum(obj.tick, ['ms', 'duration_ms', 'compute_ms']) ?? null,
    decoder: pickDecoder(obj) ?? null,
    warnings: Array.isArray(obj.warnings)
      ? obj.warnings.filter((w: unknown) => typeof w === 'string') : [],
    validation_panel: Array.isArray(obj.validation_panel)
      ? obj.validation_panel : null,
    honesty: obj.honesty && typeof obj.honesty === 'object'
      ? obj.honesty : null,
    pure_connectome: parsePureConnectome(obj) ?? null,
    shuffle_bench: parseShuffleBench(obj.shuffle_bench ?? obj.shuffleBench)
      ?? null,
  }
}

export async function fetchHealth(): Promise<BackendHealth | null> {
  try {
    const r = await fetch(`${apiUrl.replace(/\/$/, '')}/health`,
                          { signal: AbortSignal.timeout(2500) })
    if (!r.ok) return null
    return parseHealth(await r.json())
  } catch {
    return null
  }
}

export interface BackendClient {
  send: (msg: Record<string, unknown>) => void
  setSource: (s: SourceMode) => void
  close: () => void
}

/**
 * Bidirectional backend client with exponential-backoff reconnection.
 * source: 'auto' (live when reachable, else browser fallback),
 * 'live' (keep retrying, never mock), 'mock' (never connect).
 * Status: connected (backend+LLM), connectome-only (backend, LLM offline),
 * connecting, mock (browser fallback running).
 */
export function connectBackend(
  onPayload: (p: TickPayload) => void,
  onStatus: (s: ConnectionState) => void,
  onHealth: (h: BackendHealth | null) => void = () => {},
  onInspect: (n: NeuronInspect) => void = () => {},
): BackendClient {
  let closed = false
  let source: SourceMode = 'auto'
  let ws: WebSocket | null = null
  let attempt = 0
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let healthTimer: ReturnType<typeof setInterval> | null = null
  let llmAvailable = false

  const statusForOpen = (): ConnectionState =>
    llmAvailable ? 'connected' : 'connectome-only'

  async function pollHealth() {
    const h = await fetchHealth()
    // A timed-out/failed poll (spiking ticks starving /health) is
    // absence of evidence: keep last-known availability and health.
    // Treating null as "LLM unavailable" degraded the pills to
    // CONNECTOME-ONLY / LLM OFFLINE while ticks were fine.
    if (!h) return h
    onHealth(h)
    llmAvailable = !!(h.llm?.available ?? h.ollama.available)
    if (ws && ws.readyState === WebSocket.OPEN) onStatus(statusForOpen())
    return h
  }

  function scheduleReconnect() {
    if (closed || source === 'mock') return
    const delay = Math.min(15000, 1000 * 2 ** attempt) + Math.random() * 400
    attempt += 1
    reconnectTimer = setTimeout(connect, delay)
  }

  function connect() {
    if (closed || source === 'mock') { onStatus('mock'); return }
    onStatus(attempt === 0 ? 'connecting' : (source === 'live' ? 'connecting' : 'mock'))
    void pollHealth()
    try { ws = new WebSocket(wsUrl) } catch { onStatus('mock'); scheduleReconnect(); return }
    const openTimer = setTimeout(() => {
      if (ws && ws.readyState !== WebSocket.OPEN) ws.close()
    }, 3000)
    ws.onopen = () => {
      clearTimeout(openTimer)
      attempt = 0
      onStatus(statusForOpen())
      void pollHealth()
    }
    ws.onmessage = (e) => {
      try {
        const raw = JSON.parse(String(e.data))
        const payload = normalizePayload(raw)
        if (!payload) {
          // Standalone inspect response (not riding a tick).
          const inspect = raw && typeof raw === 'object'
            ? parseNeuronInspect(raw.neuron_inspect ?? raw.neuronInspect)
            : undefined
          if (inspect) onInspect(inspect)
          return
        }
        // Tick payload is primary LLM evidence: non-offline status
        // proves the lane is up even if health polls are starving.
        // (Offline payload alone never downgrades here — health
        // positively reporting unavailable decides that.)
        if (payload.llm.status !== 'offline' && !llmAvailable) {
          llmAvailable = true
          onStatus('connected')
        }
        onPayload(payload)
      } catch { /* ignore malformed tick */ }
    }
    ws.onerror = () => { /* onclose handles reconnect */ }
    ws.onclose = () => {
      clearTimeout(openTimer)
      ws = null
      if (closed) return
      onStatus(source === 'live' ? 'connecting' : 'mock')
      scheduleReconnect()
    }
  }

  connect()
  healthTimer = setInterval(() => { if (source !== 'mock') void pollHealth() }, 15000)

  return {
    send: (msg) => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg))
    },
    setSource: (s) => {
      source = s
      attempt = 0
      if (reconnectTimer) clearTimeout(reconnectTimer)
      if (s === 'mock') {
        ws?.close(); ws = null; onStatus('mock')
      } else if (!ws || ws.readyState === WebSocket.CLOSED) {
        connect()
      }
    },
    close: () => {
      closed = true
      if (reconnectTimer) clearTimeout(reconnectTimer)
      if (healthTimer) clearInterval(healthTimer)
      ws?.close()
    },
  }
}
