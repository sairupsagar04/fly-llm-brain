/** Mission Mode types + parsing.
 * Backend (flybrain/missions.py) owns the state machine and scoring;
 * the frontend only renders the streamed mission payload. A mission
 * sets a stimulus and scores the outcome -- steering stays the
 * sense->connectome->decoder pipeline, failure is shown honestly. */

export type MissionId = 'forage' | 'escape' | 'choice' | 'obstacle' | 'conflict' | 'chase'
export type MissionPhase =
  | 'idle' | 'running' | 'success' | 'failed' | 'between' | 'complete'

export interface MissionTarget {
  pos: [number, number, number]
  kind: 'sugar' | 'bitter' | 'threat' | 'dot'
  label: string
}
export interface MissionGate {
  z: number; x: number; radius: number; passed: boolean
}
export interface MissionResult {
  mission: string; success: boolean; score: number
  reason: string; time_s: number
}
export interface MissionState {
  phase: MissionPhase
  mission: MissionId | null
  title: string | null
  objective: string | null
  stimulus: string | null
  stage: string
  elapsed_s: number
  timeout_s: number
  remaining_s: number
  score: number
  reason: string
  metrics: Record<string, unknown>
  targets: MissionTarget[]
  gates: MissionGate[]
  trace: [number, number, number][]
  demo: boolean
  demo_queue: string[]
  demo_results: MissionResult[]
  honesty: string
}

export const IDLE_MISSION: MissionState = {
  phase: 'idle', mission: null, title: null, objective: null,
  stimulus: null, stage: '', elapsed_s: 0, timeout_s: 0,
  remaining_s: 0, score: 0, reason: '', metrics: {}, targets: [],
  gates: [], trace: [], demo: false, demo_queue: [],
  demo_results: [], honesty: '',
}

const PHASES: MissionPhase[] = [
  'idle', 'running', 'success', 'failed', 'between', 'complete',
]
const IDS: MissionId[] = ['forage', 'escape', 'choice', 'obstacle', 'conflict', 'chase']

const num = (x: unknown, d = 0): number =>
  (typeof x === 'number' && Number.isFinite(x) ? x : d)
const str = (x: unknown): string => (typeof x === 'string' ? x : '')
const vec = (x: unknown): [number, number, number] | null =>
  Array.isArray(x) && x.length === 3
    ? [num(x[0]), num(x[1]), num(x[2])] : null

/** Defensive parse: older backends omit mission entirely. */
export function parseMission(v: unknown): MissionState | undefined {
  if (!v || typeof v !== 'object') return undefined
  const m = v as Record<string, any>
  if (!PHASES.includes(m.phase)) return undefined
  return {
    phase: m.phase,
    mission: IDS.includes(m.mission) ? m.mission : null,
    title: typeof m.title === 'string' ? m.title : null,
    objective: typeof m.objective === 'string' ? m.objective : null,
    stimulus: typeof m.stimulus === 'string' ? m.stimulus : null,
    stage: str(m.stage),
    elapsed_s: num(m.elapsed_s),
    timeout_s: num(m.timeout_s),
    remaining_s: num(m.remaining_s),
    score: num(m.score),
    reason: str(m.reason),
    metrics: (m.metrics && typeof m.metrics === 'object')
      ? m.metrics : {},
    targets: Array.isArray(m.targets)
      ? m.targets.flatMap((t: any) => {
          const pos = vec(t?.pos)
          return pos ? [{
            pos,
            kind: (['bitter', 'threat', 'dot'].includes(t.kind)
              ? t.kind : 'sugar') as MissionTarget['kind'],
            label: str(t.label) || 'TARGET',
          }] : []
        })
      : [],
    gates: Array.isArray(m.gates)
      ? m.gates.map((g: any) => ({
          z: num(g?.z), x: num(g?.x),
          radius: num(g?.radius, 1.3), passed: !!g?.passed,
        }))
      : [],
    trace: Array.isArray(m.trace)
      ? m.trace.flatMap((p: unknown) => {
          const v3 = vec(p)
          return v3 ? [v3] : []
        })
      : [],
    demo: !!m.demo,
    demo_queue: Array.isArray(m.demo_queue)
      ? m.demo_queue.map(String) : [],
    demo_results: Array.isArray(m.demo_results)
      ? m.demo_results.map((r: any) => ({
          mission: str(r?.mission), success: !!r?.success,
          score: num(r?.score), reason: str(r?.reason),
          time_s: num(r?.time_s),
        }))
      : [],
    honesty: str(m.honesty),
  }
}

/** Timer fraction remaining for the HUD bar (0..1). */
export function missionTimeFraction(m: MissionState): number {
  if (m.timeout_s <= 0) return 0
  return Math.max(0, Math.min(1, m.remaining_s / m.timeout_s))
}

/** One-line metric readout for the HUD, from measured values only. */
export function missionMetricLine(m: MissionState): string {
  const x = m.metrics as Record<string, any>
  switch (m.mission) {
    case 'forage':
      return `dist ${num(x.distance_to_sugar_m).toFixed(2)} m · ` +
        `odor L ${num(x.odor_left).toFixed(2)} / R ${num(x.odor_right).toFixed(2)} · ` +
        `taste ${num(x.taste_sweet).toFixed(2)} · feeding ${num(x.feeding).toFixed(2)}`
    case 'choice':
      return `odor L ${num(x.odor_left).toFixed(2)} / R ${num(x.odor_right).toFixed(2)} · ` +
        `sweet ${num(x.taste_sweet).toFixed(2)} vs bitter ${num(x.taste_bitter).toFixed(2)} · ` +
        `turn ${num(x.turn_command).toFixed(2)}`
    case 'escape': {
      const trials = Array.isArray(x.trials) ? x.trials : []
      const done = trials.map((t: any) =>
        `${t.condition} ${t.latency_ticks ?? '—'} ticks`).join(' · ')
      const cur = x.current_trial
        ? `now ${x.current_trial.condition}: escape ` +
          `${num(x.current_trial.escape_command).toFixed(2)}, ` +
          `moved ${num(x.current_trial.displacement_m).toFixed(1)} m`
        : ''
      return [done, cur].filter(Boolean).join(' · ') || 'awaiting threat'
    }
    case 'obstacle':
      return `gates ${num(x.gates_passed)}/3 · rock contacts ` +
        `${num(x.collisions)} · prox ${num(x.prox).toFixed(2)}`
    case 'conflict':
      return `choice ${x.choice ?? 'undecided'} · peak escape ` +
        `${num(x.peak_escape_command).toFixed(2)} · peak feeding ` +
        `${num(x.peak_feeding).toFixed(2)} · looming ` +
        `${num(x.looming).toFixed(2)} · sugar ` +
        `${x.distance_to_sugar_m ?? '—'} m`
    case 'chase':
      return `dot ${x.dot_distance_m ?? '—'} m (closest ` +
        `${x.min_dot_distance_m ?? '—'} m) · strength ` +
        `${num(x.dot_strength).toFixed(2)} · side ` +
        `${num(x.dot_side).toFixed(2)} · turn ` +
        `${num(x.turn_command).toFixed(2)}`
    default:
      return ''
  }
}

export const MISSION_BUTTONS: readonly (readonly [MissionId | 'demo', string])[] = [
  ['forage', 'Forage'],
  ['escape', 'Escape'],
  ['choice', 'Choice'],
  ['obstacle', 'Obstacle'],
  ['conflict', 'Conflict'],
  ['chase', 'Chase dot'],
  ['demo', '▶ Auto-demo'],
]
