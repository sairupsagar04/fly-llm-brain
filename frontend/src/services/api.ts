import type {
  BackendHealth, ConnectionState, ControlMode, FlightState, Pathways,
  SourceMode, TickPayload,
} from '../store/useSimStore'

const apiUrl = (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000'
export const wsUrl = (import.meta.env.VITE_WS_URL as string | undefined)
  ?? apiUrl.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws'

const STATE_MAP: Record<string, FlightState> = {
  CRUISING: 'CRUISING', AVOIDING: 'AVOIDING', EVADING: 'EVADING',
  FORAGING: 'FORAGING', LANDED: 'LANDED',
  APPROACHING: 'FORAGING', ESCAPING: 'EVADING', HOVERING: 'CRUISING',
}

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
  return {
    tick: p.tick,
    fly: { pos: vec(p.fly.pos), vel: vec(p.fly.vel), rot: vec(p.fly.rot), wing_speed: num(p.fly.wing_speed, 1) },
    sensory: {
      vision_left: num(p.sensory.vision_left), vision_center: num(p.sensory.vision_center),
      vision_right: num(p.sensory.vision_right), looming: num(p.sensory.looming),
      odor_left: num(p.sensory.odor_left, num(p.sensory.odor) / 2),
      odor_right: num(p.sensory.odor_right, num(p.sensory.odor) / 2),
      odor: num(p.sensory.odor), ground: num(p.sensory.ground), light: num(p.sensory.light, 0.85),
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
    },
    training: p.training && typeof p.training === 'object' ? p.training : undefined,
    pathways,
    mode: (['connectome_rate', 'connectome_spiking', 'evolved_mlp', 'reflex_baseline']
      .includes(p.mode) ? p.mode : undefined) as ControlMode | undefined,
    motor_raw: p.motor_raw && typeof p.motor_raw === 'object' ? p.motor_raw : undefined,
    world: p.world && Array.isArray(p.world.obstacles) && Array.isArray(p.world.foods)
      ? p.world : undefined,
  }
}

export async function fetchHealth(): Promise<BackendHealth | null> {
  try {
    const r = await fetch(`${apiUrl.replace(/\/$/, '')}/health`,
                          { signal: AbortSignal.timeout(2500) })
    if (!r.ok) return null
    const h = await r.json()
    return {
      llm_status: String(h.llm_status ?? 'connectome-only'),
      connectome: h.connectome ?? null,
      ollama: { available: !!h.ollama?.available, model: h.ollama?.model ?? null },
    }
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
 * Status: connected (backend+LLM), connectome-only (backend, no Ollama),
 * connecting, mock (browser fallback running).
 */
export function connectBackend(
  onPayload: (p: TickPayload) => void,
  onStatus: (s: ConnectionState) => void,
  onHealth: (h: BackendHealth | null) => void = () => {},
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
    onHealth(h)
    llmAvailable = !!h?.ollama.available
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
        const payload = normalizePayload(JSON.parse(String(e.data)))
        if (payload) onPayload(payload)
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
