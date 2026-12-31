/** Fly Connectome Lab frontend contract (defensive).
 * Backend (parallel track) is expected to provide:
 *  - payload.pure_connectome: boolean; WS {type:'set_pure_connectome', value}
 *  - health/payload shuffle_bench: real-vs-shuffled benchmark summary
 *  - WS {type:'inspect_neuron', id} -> payload.neuron_inspect
 *  - WS {type:'silence_neuron', id, silenced}
 * Every parser here tolerates absent/aliased/garbage fields so the
 * UI degrades to an honest "not reported yet" instead of crashing
 * or inventing numbers. */
import type { CausalityTrace } from './causality'
import type { MissionId } from './mission'

const numOrNull = (x: unknown): number | null =>
  (typeof x === 'number' && Number.isFinite(x) ? x : null)
const str = (x: unknown): string =>
  (typeof x === 'string' ? x : typeof x === 'number' ? String(x) : '')
const isObj = (x: unknown): x is Record<string, any> =>
  !!x && typeof x === 'object' && !Array.isArray(x)

/* ---------------- challenges + share-link replay ---------------- */

export type ChallengeId = 'predator' | 'food' | 'conflict'
export const CHALLENGES: readonly {
  id: ChallengeId; label: string; mission: MissionId; blurb: string
}[] = [
  { id: 'predator', label: 'Predator attack', mission: 'escape',
    blurb: 'looming-threat escape mission (measured latency)' },
  { id: 'food', label: 'Find food', mission: 'forage',
    blurb: 'forage mission — odor-guided approach to sugar' },
  { id: 'conflict', label: 'Conflict: food + threat', mission: 'choice',
    blurb: 'sweet-vs-bitter choice mission + a looming threat spawned at start' },
]
export const isChallengeId = (x: unknown): x is ChallengeId =>
  x === 'predator' || x === 'food' || x === 'conflict'

export interface ShareState { seed: number | null; scenario: ChallengeId | null }

/** Decode ?seed=123&scenario=predator (challenge= accepted as alias).
 *  Invalid values decode to null, never NaN/garbage into the sim. */
export function decodeShareParams(search: string): ShareState {
  const q = new URLSearchParams(
    search.startsWith('?') ? search.slice(1) : search)
  const rawSeed = q.get('seed')
  const seedNum = rawSeed === null ? NaN : Number(rawSeed)
  const scenario = q.get('scenario') ?? q.get('challenge')
  return {
    seed: Number.isFinite(seedNum) ? Math.trunc(seedNum) : null,
    scenario: isChallengeId(scenario) ? scenario : null,
  }
}

/** Encode seed+scenario into a full shareable URL, preserving the
 *  current origin/path and any unrelated params (e.g. freeze/dev). */
export function buildShareUrl(
  currentUrl: string, seed: number | null, scenario: ChallengeId | null,
): string {
  const url = new URL(currentUrl)
  if (seed === null) url.searchParams.delete('seed')
  else url.searchParams.set('seed', String(Math.trunc(seed)))
  if (scenario === null) {
    url.searchParams.delete('scenario'); url.searchParams.delete('challenge')
  } else {
    url.searchParams.set('scenario', scenario)
    url.searchParams.delete('challenge')
  }
  return url.toString()
}

/* ---------------- pure connectome flag ---------------- */

export function parsePureConnectome(p: Record<string, any>): boolean | undefined {
  for (const k of ['pure_connectome', 'pureConnectome', 'pure']) {
    if (typeof p[k] === 'boolean') return p[k]
  }
  return undefined
}

/* ---------------- real vs shuffled benchmark ---------------- */

export interface ShuffleRow {
  label: string; real: number | null; shuffled: number | null
  delta: number | null
}
export interface ShuffleBench {
  rows: ShuffleRow[]; note: string; trials: number | null
}

function metricRecord(v: unknown): Record<string, number> {
  if (!isObj(v)) return {}
  const out: Record<string, number> = {}
  for (const [k, val] of Object.entries(v)) {
    const n = numOrNull(val)
    if (n !== null) out[k] = n
  }
  return out
}

/** Normalise shuffle_bench from any plausible backend shape:
 *  {real:{metric:n}, shuffled:{metric:n}, note?, trials?/n?},
 *  {rows|metrics:[{label|metric|name, real, shuffled, delta?}]},
 *  or flat {real_escape_rate, shuffled_escape_rate, ...}.
 *  Returns undefined when nothing numeric is reported. */
export function parseShuffleBench(v: unknown): ShuffleBench | undefined {
  if (!isObj(v)) return undefined
  const note = str(v.note ?? v.summary ?? v.protocol ?? v.honesty)
  const trials = numOrNull(v.trials ?? v.n ?? v.n_trials ?? v.seeds)
  const rows: ShuffleRow[] = []
  const push = (label: string, real: number | null,
                shuffled: number | null, delta?: number | null) => {
    if (!label || (real === null && shuffled === null)) return
    rows.push({
      label, real, shuffled,
      delta: delta ?? (real !== null && shuffled !== null
        ? Math.round((real - shuffled) * 1e6) / 1e6 : null),
    })
  }
  const list = Array.isArray(v.rows) ? v.rows
    : Array.isArray(v.metrics) ? v.metrics
    : Array.isArray(v.results) ? v.results : null
  if (list) {
    for (const r of list) {
      if (!isObj(r)) continue
      push(str(r.label ?? r.metric ?? r.name ?? r.measure),
        numOrNull(r.real ?? r.true ?? r.connectome ?? r.real_value),
        numOrNull(r.shuffled ?? r.shuffle ?? r.control ?? r.shuffled_value),
        numOrNull(r.delta ?? r.difference))
    }
  }
  if (rows.length === 0) {
    const real = metricRecord(
      v.real ?? v.true_connectome ?? v.connectome ?? v.real_connectome)
    const shuffled = metricRecord(
      v.shuffled ?? v.shuffled_connectome ?? v.control ?? v.shuffle)
    const labels = [...new Set([...Object.keys(real), ...Object.keys(shuffled)])]
    for (const label of labels) {
      push(label, real[label] ?? null, shuffled[label] ?? null)
    }
  }
  if (rows.length === 0) {
    // Flat real_<metric> / shuffled_<metric> pairs.
    const flat = metricRecord(v)
    for (const [k, val] of Object.entries(flat)) {
      if (k.startsWith('real_')) {
        const metric = k.slice('real_'.length)
        push(metric, val, flat[`shuffled_${metric}`] ?? null)
      }
    }
  }
  return rows.length > 0 ? { rows, note, trials } : undefined
}

/* ---------------- neuron inspect ---------------- */

export interface NeuronLink {
  id: string; label: string; weight: number | null
  activity: number | null; transmitter: string
}
export interface NeuronInspect {
  id: string; label: string; type: string; role: string
  activity: number | null; silenced: boolean | null
  inputs: NeuronLink[]; outputs: NeuronLink[]; note: string
}

function parseLinks(v: unknown): NeuronLink[] {
  if (!Array.isArray(v)) return []
  const out: NeuronLink[] = []
  for (const e of v) {
    if (typeof e === 'string' || typeof e === 'number') {
      out.push({ id: String(e), label: String(e), weight: null,
                 activity: null, transmitter: '' })
    } else if (isObj(e)) {
      const id = str(e.id ?? e.neuron_id ?? e.pre ?? e.post ?? e.name ?? e.label)
      if (!id) continue
      out.push({
        id, label: str(e.label ?? e.name ?? e.type) || id,
        weight: numOrNull(e.weight ?? e.w ?? e.synapses ?? e.count),
        activity: numOrNull(e.activity ?? e.activation ?? e.rate),
        transmitter: str(e.transmitter ?? e.nt),
      })
    }
    if (out.length >= 24) break
  }
  return out
}

export function parseNeuronInspect(v: unknown): NeuronInspect | undefined {
  if (!isObj(v)) return undefined
  const id = str(v.id ?? v.neuron_id ?? v.root_id ?? v.name)
  if (!id) return undefined
  return {
    id,
    label: str(v.label ?? v.name ?? v.cell_type ?? v.type) || id,
    type: str(v.type ?? v.cell_type ?? v.class),
    role: str(v.role ?? v.pool ?? v.region),
    activity: numOrNull(v.activity ?? v.activation ?? v.rate ?? v.mean),
    silenced: typeof v.silenced === 'boolean' ? v.silenced : null,
    inputs: parseLinks(v.inputs ?? v.incoming ?? v.pre ?? v.presynaptic),
    outputs: parseLinks(v.outputs ?? v.outgoing ?? v.post ?? v.postsynaptic),
    note: str(v.note ?? v.honesty ?? v.error),
  }
}

/** Wire id: integer-like ids go as numbers (backend neuron ids are
 *  numeric in FlyWire/MaleCNS), pool/label ids stay strings. */
export function neuronIdForWire(id: string): string | number {
  return /^-?\d+$/.test(id.trim()) ? Number(id) : id
}

/* ---------------- live neuron graph model ---------------- */

export type GraphColumn = 'sensory' | 'pool' | 'motor'
export interface GraphNode {
  id: string; label: string; column: GraphColumn
  activation: number | null; count: number | null
  /** Pool/relay nodes can be silenced; sensor/motor readouts cannot. */
  silenceable: boolean
}
export interface GraphEdge {
  pre: string; post: string; weight: number
  sign: 1 | -1; highlighted: boolean
}
export interface NeuronGraph {
  nodes: GraphNode[]; edges: GraphEdge[]; source: 'pathways' | 'causality'
  highlightLabel: string
}

export interface PathwayLike {
  nodes: { id: string; role: string; label: string; activation: number }[]
  edges: { pre: string; post: string; weight: number; sign: 1 | -1
           contribution: number }[]
  top_motor_chain: string[]
}

/** Graph from backend top pathways; the top motor chain
 *  (sensory -> relay -> motor) is the highlighted pathway. */
export function pathwayGraph(p: PathwayLike): NeuronGraph {
  const col = (role: string): GraphColumn =>
    role === 'sensory' ? 'sensory' : role === 'motor' ? 'motor' : 'pool'
  const perCol: Record<GraphColumn, number> = { sensory: 0, pool: 0, motor: 0 }
  const nodes: GraphNode[] = []
  for (const n of p.nodes) {
    const c = col(n.role)
    if (perCol[c] >= 6) continue
    perCol[c] += 1
    nodes.push({
      id: n.id, label: n.label || n.id, column: c,
      activation: numOrNull(n.activation), count: null,
      silenceable: c === 'pool',
    })
  }
  const ids = new Set(nodes.map(n => n.id))
  const chain = new Set<string>()
  for (let i = 0; i + 1 < p.top_motor_chain.length; i++) {
    chain.add(`${p.top_motor_chain[i]}→${p.top_motor_chain[i + 1]}`)
  }
  const edges: GraphEdge[] = p.edges
    .filter(e => ids.has(e.pre) && ids.has(e.post))
    .map(e => ({
      pre: e.pre, post: e.post,
      weight: Math.abs(e.contribution) || Math.abs(e.weight),
      sign: e.sign, highlighted: chain.has(`${e.pre}→${e.post}`),
    }))
  return {
    nodes, edges, source: 'pathways',
    highlightLabel: p.top_motor_chain.length > 1
      ? `highlighted: top motor chain ${p.top_motor_chain.join(' → ')}`
      : 'no top motor chain reported this tick',
  }
}

const CAUSALITY_CHAINS: {
  sensor: string; sensorLabel: string; sensorKeys: string[]
  pools: [string, string][]; motor: string; motorLabel: string
  motorKey: string
}[] = [
  { sensor: 'sensor:odor', sensorLabel: 'odor', sensorKeys: ['odor_left', 'odor_right'],
    pools: [['orn_left', 'ORN L'], ['orn_right', 'ORN R']],
    motor: 'motor:turn', motorLabel: 'turn', motorKey: 'turn' },
  { sensor: 'sensor:looming', sensorLabel: 'looming', sensorKeys: ['looming'],
    pools: [['lplc2', 'LPLC2'], ['dnp01', 'DNp01 (GF)']],
    motor: 'motor:escape', motorLabel: 'escape', motorKey: 'escape' },
  { sensor: 'sensor:vision', sensorLabel: 'prox vision',
    sensorKeys: ['vision_left', 'vision_center', 'vision_right'],
    pools: [['lc4_left', 'LC4 L'], ['lc4_right', 'LC4 R'],
            ['dna_left', 'DNa L'], ['dna_right', 'DNa R']],
    motor: 'motor:thrust', motorLabel: 'thrust', motorKey: 'thrust_signed' },
  { sensor: 'sensor:taste', sensorLabel: 'taste',
    sensorKeys: ['taste_sweet', 'taste_bitter', 'feeding'],
    pools: [], motor: 'motor:proboscis', motorLabel: 'proboscis',
    motorKey: 'proboscis_extend' },
]

/** Graph from the causality payload when no pathway list exists:
 *  sensor channels -> named neuron pools (population means + counts)
 *  -> motor commands. The strongest live chain is highlighted;
 *  taste has no pool in the extract, so its edge is direct and
 *  labelled interface-only by the caller. No values invented. */
export function causalityGraph(c: CausalityTrace): NeuronGraph {
  const nodes = new Map<string, GraphNode>()
  const edges: GraphEdge[] = []
  const add = (n: GraphNode) => { if (!nodes.has(n.id)) nodes.set(n.id, n) }
  let best: { score: number; edgeKeys: Set<string>; label: string } | null = null
  for (const chain of CAUSALITY_CHAINS) {
    const sensorValue = Math.max(
      0, ...chain.sensorKeys.map(k => c.sensors[k] ?? 0))
    add({ id: chain.sensor, label: chain.sensorLabel, column: 'sensory',
          activation: sensorValue, count: null, silenceable: false })
    const command = c.commands[chain.motorKey] ?? 0
    add({ id: chain.motor, label: chain.motorLabel, column: 'motor',
          activation: command, count: null, silenceable: false })
    const poolNodes: GraphNode[] = chain.pools.map(([key, label]) => {
      const pool = c.pools[key] ?? { mean: null, count: 0 }
      const node: GraphNode = {
        id: key, label, column: 'pool', activation: pool.mean,
        count: pool.count, silenceable: pool.count > 0,
      }
      add(node)
      return node
    })
    const stops = [chain.sensor, ...poolNodes.map(n => n.id), chain.motor]
    const edgeKeys = new Set<string>()
    for (let i = 0; i + 1 < stops.length; i++) {
      const post = nodes.get(stops[i + 1])
      const w = Math.abs(post?.activation ?? 0)
      edges.push({ pre: stops[i], post: stops[i + 1], weight: w,
                   sign: 1, highlighted: false })
      edgeKeys.add(`${stops[i]}→${stops[i + 1]}`)
    }
    const poolSignal = poolNodes.length
      ? Math.max(0, ...poolNodes.map(n => Math.abs(n.activation ?? 0)))
      : sensorValue
    const score = sensorValue * poolSignal * Math.abs(command)
    if (score > 0 && (!best || score > best.score)) {
      best = {
        score, edgeKeys,
        label: `${chain.sensorLabel} → ` +
          `${poolNodes.map(n => n.label).join(' → ') || 'interface only'}` +
          ` → ${chain.motorLabel}`,
      }
    }
  }
  if (best) {
    for (const e of edges) {
      e.highlighted = best.edgeKeys.has(`${e.pre}→${e.post}`)
    }
  }
  return {
    nodes: [...nodes.values()], edges, source: 'causality',
    highlightLabel: best
      ? `highlighted: strongest live chain ${best.label}`
      : 'no live chain above zero this tick — nothing highlighted',
  }
}
