import type { FlightState, TickPayload } from '../store/useSimStore'

const apiUrl = (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000'
export const wsUrl = (import.meta.env.VITE_WS_URL as string | undefined)
  ?? apiUrl.replace(/^http/, 'ws').replace(/\/$/, '') + '/ws'

const STATE_MAP: Record<string, FlightState> = {
  CRUISING: 'CRUISING', AVOIDING: 'AVOIDING', EVADING: 'EVADING',
  FORAGING: 'FORAGING', LANDED: 'LANDED',
  // legacy backend states from the indoor version
  APPROACHING: 'FORAGING', ESCAPING: 'EVADING', HOVERING: 'CRUISING',
}

/** Validate + normalise a backend tick (Option B: Python PPO/connectome
 *  service streaming weights/telemetry). Unknown fields are tolerated;
 *  missing sensory channels default to 0 rather than crashing the board. */
export function normalizePayload(v: unknown): TickPayload | null {
  if (!v || typeof v !== 'object') return null
  const p = v as Record<string, any>
  if (typeof p.tick !== 'number' || !p.fly || !p.sensory || !p.motor || !p.llm) return null
  const num = (x: unknown, d = 0) => (typeof x === 'number' && Number.isFinite(x) ? x : d)
  const vec = (x: unknown): [number, number, number] =>
    Array.isArray(x) && x.length === 3 ? [num(x[0]), num(x[1]), num(x[2])] : [0, 0, 0]
  return {
    tick: p.tick,
    fly: { pos: vec(p.fly.pos), vel: vec(p.fly.vel), rot: vec(p.fly.rot), wing_speed: num(p.fly.wing_speed, 1) },
    sensory: {
      vision_left: num(p.sensory.vision_left), vision_center: num(p.sensory.vision_center),
      vision_right: num(p.sensory.vision_right), looming: num(p.sensory.looming),
      odor_left: num(p.sensory.odor_left, num(p.sensory.odor) / 2),
      odor_right: num(p.sensory.odor_right, num(p.sensory.odor) / 2),
      odor: num(p.sensory.odor), ground: num(p.sensory.ground), light: num(p.sensory.light, 0.85),
      ray_distances: Array.isArray(p.sensory.ray_distances) ? p.sensory.ray_distances.map((d: unknown) => num(d, Infinity)) : [],
    },
    motor: {
      left_turn: num(p.motor.left_turn), right_turn: num(p.motor.right_turn),
      thrust: num(p.motor.thrust), escape: num(p.motor.escape),
      climb: num(p.motor.climb), dive: num(p.motor.dive), pitch: num(p.motor.pitch),
    },
    state: STATE_MAP[String(p.state)] ?? 'CRUISING',
    llm: {
      prompt_summary: String(p.llm.prompt_summary ?? ''),
      sensory_injection: (p.llm.sensory_injection && typeof p.llm.sensory_injection === 'object')
        ? p.llm.sensory_injection : {},
      interpreted_intent: String(p.llm.interpreted_intent ?? p.llm.reasoning ?? ''),
      active_neurons: Array.isArray(p.llm.active_neurons) ? p.llm.active_neurons.map(String) : [],
      reasoning: String(p.llm.reasoning ?? ''),
      latency_ms: num(p.llm.latency_ms),
    },
    training: p.training && typeof p.training === 'object' ? p.training : undefined,
  }
}

/** Try backend WebSocket; on any failure the caller stays in labelled Mock Mode. */
export function connectBackend(onPayload: (p: TickPayload) => void, onStatus: (s: 'connected' | 'mock') => void) {
  let closed = false, opened = false
  let ws: WebSocket | null = null
  try { ws = new WebSocket(wsUrl) } catch { onStatus('mock'); return () => {} }
  const timer = setTimeout(() => { if (!opened) { ws?.close(); onStatus('mock') } }, 2500)
  ws.onopen = () => { opened = true; clearTimeout(timer); onStatus('connected') }
  ws.onmessage = (e) => {
    try {
      const payload = normalizePayload(JSON.parse(String(e.data)))
      if (payload) onPayload(payload)
    } catch { /* ignore malformed tick */ }
  }
  ws.onerror = () => { if (!opened) onStatus('mock') }
  ws.onclose = () => { clearTimeout(timer); if (!closed) onStatus('mock') }
  fetch(`${apiUrl.replace(/\/$/, '')}/health`, { signal: AbortSignal.timeout(2000) }).catch(() => undefined)
  return () => { closed = true; clearTimeout(timer); ws?.close() }
}
