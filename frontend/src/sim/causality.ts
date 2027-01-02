/** Live causality trace + viewer-trial types/parsing.
 * Backend (flybrain/causality.py) computes every number from the
 * same tick's sensory channels, connectome activation vector,
 * decoder components and filtered commands. The frontend only
 * renders it — no derived neuron values are invented here. */

export type TrialKind = 'food' | 'bitter' | 'threat' | 'obstacle'
export type TrialPhase = 'idle' | 'running' | 'success' | 'failed'

export interface PoolReadout { mean: number | null; count: number }
export interface ComponentSplit {
  connectome: number; interface_total: number
  connectome_share: number | null; interface_share: number | null
  [k: string]: number | null
}
export interface CausalityTrace {
  tick: number; state: string; mode: string; brain_source: string
  gf_cut: boolean
  sensors: Record<string, number>
  channels_injected: Record<string, number>
  pools: Record<string, PoolReadout>
  taste_pool: { mean: number | null; count: number; label: string; route: string }
  components: Record<string, ComponentSplit>
  commands_raw: Record<string, number>
  commands: Record<string, number>
  honesty: string
}
export interface TrialState {
  phase: TrialPhase; kind: TrialKind | null
  source: 'viewer' | 'random' | null; seed: number | null
  target_pos: [number, number, number] | null
  elapsed_s: number; timeout_s: number; reason: string
  metrics: {
    distance_m?: number | null; min_distance_m?: number | null
    displacement_m?: number | null; heading_change_rad?: number | null
    response_latency_ticks?: number | null; gf_cut?: boolean
    contact?: boolean; clearance_m?: number | null
    peaks?: Record<string, number>
  }
  honesty: string
}
export const IDLE_TRIAL: TrialState = {
  phase: 'idle', kind: null, source: null, seed: null,
  target_pos: null, elapsed_s: 0, timeout_s: 0, reason: '',
  metrics: {}, honesty: '',
}

const num = (x: unknown, d = 0): number =>
  (typeof x === 'number' && Number.isFinite(x) ? x : d)
const numOrNull = (x: unknown): number | null =>
  (typeof x === 'number' && Number.isFinite(x) ? x : null)
const str = (x: unknown): string => (typeof x === 'string' ? x : '')
function numRecord(v: unknown): Record<string, number> {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return {}
  const out: Record<string, number> = {}
  for (const [k, val] of Object.entries(v as Record<string, unknown>)) {
    const n = numOrNull(val)
    if (n !== null) out[k] = n
  }
  return out
}

export function parseCausality(v: unknown): CausalityTrace | undefined {
  if (!v || typeof v !== 'object') return undefined
  const c = v as Record<string, any>
  if (!c.pools || typeof c.pools !== 'object') return undefined
  const pools: Record<string, PoolReadout> = {}
  for (const [k, val] of Object.entries(c.pools)) {
    const p = val as Record<string, any>
    pools[k] = { mean: numOrNull(p?.mean), count: num(p?.count) }
  }
  const components: Record<string, ComponentSplit> = {}
  if (c.components && typeof c.components === 'object') {
    for (const [k, val] of Object.entries(c.components)) {
      const raw = (val && typeof val === 'object')
        ? val as Record<string, unknown> : {}
      const split: ComponentSplit = {
        connectome: num(raw.connectome),
        interface_total: num(raw.interface_total),
        connectome_share: numOrNull(raw.connectome_share),
        interface_share: numOrNull(raw.interface_share),
      }
      for (const [kk, vv] of Object.entries(raw)) {
        const n = numOrNull(vv)
        if (n !== null) split[kk] = n
      }
      components[k] = split
    }
  }
  return {
    tick: num(c.tick), state: str(c.state), mode: str(c.mode),
    brain_source: str(c.brain_source), gf_cut: !!c.gf_cut,
    sensors: numRecord(c.sensors),
    channels_injected: numRecord(c.channels_injected),
    pools,
    taste_pool: {
      mean: numOrNull(c.taste_pool?.mean),
      count: num(c.taste_pool?.count),
      label: str(c.taste_pool?.label) ||
        'no labelled gustatory pool in extract',
      route: str(c.taste_pool?.route) ||
        'modelled taste -> labelled interface terms only',
    },
    components,
    commands_raw: numRecord(c.commands_raw),
    commands: numRecord(c.commands),
    honesty: str(c.honesty),
  }
}

const TRIAL_KINDS: TrialKind[] = ['food', 'bitter', 'threat', 'obstacle']
export function parseTrial(v: unknown): TrialState | undefined {
  if (!v || typeof v !== 'object') return undefined
  const t = v as Record<string, any>
  if (!['idle', 'running', 'success', 'failed'].includes(t.phase)) {
    return undefined
  }
  const m = (t.metrics && typeof t.metrics === 'object')
    ? t.metrics as Record<string, any> : {}
  return {
    phase: t.phase,
    kind: TRIAL_KINDS.includes(t.kind) ? t.kind : null,
    source: t.source === 'viewer' || t.source === 'random'
      ? t.source : null,
    seed: numOrNull(t.seed),
    target_pos: Array.isArray(t.target_pos) && t.target_pos.length === 3
      ? [num(t.target_pos[0]), num(t.target_pos[1]), num(t.target_pos[2])]
      : null,
    elapsed_s: num(t.elapsed_s), timeout_s: num(t.timeout_s),
    reason: str(t.reason),
    metrics: {
      distance_m: numOrNull(m.distance_m),
      min_distance_m: numOrNull(m.min_distance_m),
      displacement_m: numOrNull(m.displacement_m),
      heading_change_rad: numOrNull(m.heading_change_rad),
      response_latency_ticks: numOrNull(m.response_latency_ticks),
      gf_cut: !!m.gf_cut, contact: !!m.contact,
      clearance_m: numOrNull(m.clearance_m),
      peaks: numRecord(m.peaks),
    },
    honesty: str(t.honesty),
  }
}

export interface TraceRow {
  id: string; sensorLabel: string; sensorValue: number
  poolLabel: string; pool: PoolReadout
  motorLabel: string; commandValue: number
  split: ComponentSplit | undefined
}

/** The four causal chains a viewer can falsify live. Sensor and
 *  command values are payload numbers; pool means are payload
 *  population means with their neuron counts. */
export function traceRows(c: CausalityTrace): TraceRow[] {
  const s = c.sensors, p = c.pools, cmd = c.commands
  const pool = (k: string): PoolReadout =>
    p[k] ?? { mean: null, count: 0 }
  return [
    {
      id: 'odor',
      sensorLabel: `odor L ${fmt(s.odor_left)} / R ${fmt(s.odor_right)}`,
      sensorValue: Math.max(s.odor_left ?? 0, s.odor_right ?? 0),
      poolLabel: `ORN L ${fmt(p.orn_left?.mean)} (${p.orn_left?.count ?? 0})` +
        ` · R ${fmt(p.orn_right?.mean)} (${p.orn_right?.count ?? 0})` +
        ` → ALPN L ${fmt(p.alpn_left?.mean)} (${p.alpn_left?.count ?? 0})` +
        ` · R ${fmt(p.alpn_right?.mean)} (${p.alpn_right?.count ?? 0})`,
      pool: pool('orn_right'),
      motorLabel: `turn ${fmt(cmd.turn)}`,
      commandValue: cmd.turn ?? 0,
      split: c.components.turn,
    },
    {
      id: 'looming',
      sensorLabel: `looming ${fmt(s.looming)}`,
      sensorValue: s.looming ?? 0,
      poolLabel: `LPLC2 ${fmt(p.lplc2?.mean)} (${p.lplc2?.count ?? 0})` +
        ` → DNp01 ${fmt(p.dnp01?.mean)} (${p.dnp01?.count ?? 0})` +
        (c.gf_cut ? ' [CUT]' : ''),
      pool: pool('dnp01'),
      motorLabel: `escape ${fmt(cmd.escape)}`,
      commandValue: cmd.escape ?? 0,
      split: c.components.escape,
    },
    {
      id: 'vision',
      sensorLabel: `prox L ${fmt(s.vision_left)} / C ${fmt(s.vision_center)}` +
        ` / R ${fmt(s.vision_right)}`,
      sensorValue: Math.max(s.vision_left ?? 0, s.vision_center ?? 0,
        s.vision_right ?? 0),
      poolLabel: `LC4 L ${fmt(p.lc4_left?.mean)} (${p.lc4_left?.count ?? 0})` +
        ` · R ${fmt(p.lc4_right?.mean)} (${p.lc4_right?.count ?? 0})` +
        ` → DNa L ${fmt(p.dna_left?.mean)} / R ${fmt(p.dna_right?.mean)}`,
      pool: pool('lc4_left'),
      motorLabel: `turn ${fmt(cmd.turn)} · thrust ${fmt(cmd.thrust_signed)}`,
      commandValue: cmd.turn ?? 0,
      split: c.components.turn,
    },
    {
      id: 'taste',
      sensorLabel: `sweet ${fmt(s.taste_sweet)} · bitter ${fmt(s.taste_bitter)}` +
        ` · feeding ${fmt(s.feeding)}`,
      sensorValue: Math.max(s.taste_sweet ?? 0, s.taste_bitter ?? 0),
      poolLabel: c.taste_pool.count > 0
        ? `gustatory ${fmt(c.taste_pool.mean)} (${c.taste_pool.count})` +
          ' taste intensity; valence interface'
        : 'no taste pool in extract — interface only',
      pool: { mean: c.taste_pool.mean, count: c.taste_pool.count },
      motorLabel: `proboscis ${fmt(cmd.proboscis_extend)}`,
      commandValue: cmd.proboscis_extend ?? 0,
      split: c.components.proboscis_extend,
    },
  ]
}

export function fmt(v: number | null | undefined): string {
  return v == null || !Number.isFinite(v) ? '—' : v.toFixed(2)
}
export function fmtSigned(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—'
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}`
}
/** "interface 82% · connectome 18%" from payload shares. */
export function splitLine(split: ComponentSplit | undefined): string {
  if (!split || split.interface_share == null) return 'no command signal'
  return `connectome ${fmtSigned(split.connectome)} ` +
    `(${Math.round((split.connectome_share ?? 0) * 100)}%) · ` +
    `interface ${fmtSigned(split.interface_total)} ` +
    `(${Math.round(split.interface_share * 100)}%)`
}
