/**
 * TypeScript port of the Python rate connectome + calibrated decoder.
 *
 * Mirrors, constant for constant:
 *  - flybrain/connectome.py  simulate() / sensory_from_channels() /
 *    motor_population_readout() / motor_population_by_side()
 *  - flybrain/fast.py        CSR matvec form of the same update
 *  - flybrain/decoder.py     decode_calibrated() + CommandFilter,
 *    incl. MaleCNS escape/turn calibration and the labelled
 *    bilateral interface term (interface_not_connectome_not_biology)
 *  - flybrain/server.py      4 rate steps/tick @18 Hz, 32-step warm-up,
 *    excitatory_gain 1.0 / inhibitory_gain 0.6
 *
 * Update: a' = 0.35*a + 0.65*tanh(1.6*(input + E/I-weighted W a))
 * Activations and effective weights are Float64Array; weights are
 * counts/denom exactly as Python's post-normalisation computes
 * them. Parity vs Python-generated fixtures is asserted to 1e-6 in
 * rateSim.test.ts (in practice it is ~1e-12: same float64 ops,
 * same CSR summation order).
 */
import { mulberry32 } from '../engine'
import { neuronMeta, type ConnectomePack } from './pack'

export const DECAY = 0.35
export const GAIN = 1.6
export const EXCITATORY_GAIN = 1.0
export const RATE_INHIBITORY_GAIN = 0.6
export const RATE_STEPS_PER_TICK = 4
export const RATE_WARMUP_STEPS = 32
export const TICK_HZ = 18
export const TICK_DT = 1 / TICK_HZ

/** decoder.POPULATION_GAINS (interface calibration, not biology). */
export const POPULATION_GAINS = {
  turn: 4.0, thrust: 14.0, escape: 7.0, walk: 6.0,
  proboscis_extend: 6.0,
} as const
/** decoder.BILATERAL_COEFFICIENTS (labelled interface term). */
export const BILATERAL = {
  odor_turn: 0.5, odor_diff_scale: 0.016,
  odor_gate_floor: 0.15, odor_gate_span: 0.25,
  vision_turn: 0.38, vision_diff_scale: 0.25,
  vision_center_turn: 0.9, vision_center_floor: 0.45,
  looming_escape: 0.55,
  bitter_turn: 0.45, bitter_thrust: 0.3,
  feeding_proboscis: 0.85, sweet_proboscis: 0.45,
  bitter_proboscis: 0.85,
} as const
/** decoder.MALECNS_ESCAPE_CALIBRATION (rate mode). */
export const MALECNS_ESCAPE = { baseline: 0.1583, gain: 1.5 } as const
/** decoder.MALECNS_TURN_CALIBRATION (rate mode). */
export const MALECNS_TURN = {
  baseline: { dna: -0.00362, walk: 0.00724, escape_side: -0.02490 },
  gains: { dna: 15.0, walk: 4.0, escape_side: -0.5 },
} as const
export const FILTER_TAU_S: Record<string, number> = {
  turn: 0.14, thrust_signed: 0.12, escape: 0.045,
  climb: 0.12, walk: 0.12, proboscis_extend: 0.12,
}
export const FILTER_DEADBAND: Record<string, number> = {
  turn: 0.004, thrust_signed: 0.005, escape: 0.004,
  climb: 0.005, walk: 0.005, proboscis_extend: 0.005,
}

const clamp = (v: number, lo = -1, hi = 1) => Math.max(lo, Math.min(hi, v))
const clamp01 = (v: number) => clamp(v, 0, 1)

export type Channels = Record<string, number>

export interface Commands {
  turn: number; left_turn: number; right_turn: number
  thrust: number; thrust_signed: number; escape: number
  climb: number; dive: number; pitch: number
  walk: number; proboscis_extend: number
  [k: string]: number
}

export interface ComponentSplit {
  connectome: number; interface_total: number
  connectome_share: number | null; interface_share: number | null
  [k: string]: number | null
}

function shares(connectome: number, iface: number) {
  const denom = Math.abs(connectome) + Math.abs(iface)
  if (denom <= 1e-12) {
    return { connectome_share: null, interface_share: null }
  }
  return {
    connectome_share: Math.abs(connectome) / denom,
    interface_share: Math.abs(iface) / denom,
  }
}

/**
 * decoder.decode_calibrated for the MaleCNS rate brain, including
 * the evoked-composite turn readout and the pure-connectome switch
 * (every interface steering term zeroed; readout calibration stays,
 * labelled). `populationBySide` keys are "action:side".
 */
export function decodeCalibrated(
  population: Record<string, number>,
  channels: Channels,
  populationBySide: Record<string, number>,
  pureConnectome = false,
): { commands: Commands; components: Record<string, ComponentSplit> } {
  const g = (k: string) => population[k] ?? 0
  const ch = (k: string) => clamp01(channels[k] ?? 0)
  const gains = POPULATION_GAINS
  const bil = BILATERAL

  const dnaDiff = g('turn_right') - g('turn_left')
  const walkDiff = (populationBySide['walk:right'] ?? 0) -
    (populationBySide['walk:left'] ?? 0)
  const escDiff = (populationBySide['escape_jump:right'] ?? 0) -
    (populationBySide['escape_jump:left'] ?? 0)
  const turnConn =
    MALECNS_TURN.gains.dna * (dnaDiff - MALECNS_TURN.baseline.dna) +
    MALECNS_TURN.gains.walk * (walkDiff - MALECNS_TURN.baseline.walk) +
    MALECNS_TURN.gains.escape_side *
      (escDiff - MALECNS_TURN.baseline.escape_side)
  const thrustConn = gains.thrust * (g('flight') - g('stop'))
  const escapeBaseline = MALECNS_ESCAPE.baseline
  const escapeGain = MALECNS_ESCAPE.gain
  const escapeConn = escapeGain * (g('escape_jump') - escapeBaseline)
  const walk = clamp01(gains.walk * g('walk'))
  const proboscisConn = clamp01(
    gains.proboscis_extend * g('proboscis_extend'))

  const odorDiff = ch('odor_right') - ch('odor_left')
  const odorMean = 0.5 * (ch('odor_left') + ch('odor_right'))
  const odorGate = clamp01(
    (odorMean - bil.odor_gate_floor) / bil.odor_gate_span)
  let turnOdor = bil.odor_turn * odorGate *
    Math.tanh(odorDiff / bil.odor_diff_scale)
  const learnedBias = clamp(channels['learned_odor_bias'] ?? 0, 0, 0.18)
  let turnLearned = learnedBias * odorGate *
    Math.tanh(odorDiff / bil.odor_diff_scale)
  const visionDiff = ch('vision_left') - ch('vision_right')
  let turnVision = bil.vision_turn *
    Math.tanh(visionDiff / bil.vision_diff_scale)
  const centerExcess = Math.max(0, ch('vision_center') - Math.max(
    ch('vision_left'), ch('vision_right'), bil.vision_center_floor))
  const centerDir = visionDiff < -0.02 ? -1 : 1
  let turnCenter = bil.vision_center_turn * centerExcess * centerDir
  let escapeLooming = bil.looming_escape * ch('looming')
  const tasteBitter = ch('taste_bitter')
  const bitterSide = clamp(channels['bitter_side'] ?? 0, -1, 1)
  const feeding = ch('feeding')
  let turnBitter = Math.abs(bitterSide) < 0.2
    ? bil.bitter_turn * tasteBitter
    : -bil.bitter_turn * tasteBitter * bitterSide
  let thrustBitter = -bil.bitter_thrust * tasteBitter
  let probFeeding = bil.feeding_proboscis * feeding
  let probSweet = bil.sweet_proboscis * ch('taste_sweet') *
    (1 - tasteBitter)
  let probBitter = -bil.bitter_proboscis * tasteBitter
  if (pureConnectome) {
    turnOdor = turnLearned = turnVision = turnCenter = 0
    turnBitter = escapeLooming = thrustBitter = 0
    probFeeding = probSweet = probBitter = 0
  }
  const proboscis = clamp01(
    proboscisConn + probFeeding + probSweet + probBitter)
  const turnPre = turnConn + turnOdor + turnLearned + turnVision +
    turnCenter + turnBitter
  const escapePre = escapeConn + escapeLooming
  const turn = clamp(turnPre)
  const thrustPre = thrustConn + thrustBitter
  const thrustSigned = clamp(thrustPre)
  const escape = clamp01(escapePre)
  const climb = clamp(0.55 * thrustSigned + 0.65 * escape - 0.2)
  const turnIface = turnOdor + turnLearned + turnVision + turnCenter +
    turnBitter
  const probIface = probFeeding + probSweet + probBitter
  const commands: Commands = {
    turn,
    left_turn: clamp01(-turn), right_turn: clamp01(turn),
    thrust: clamp01(thrustSigned), thrust_signed: thrustSigned,
    escape, climb, dive: clamp01(-thrustSigned),
    pitch: clamp(-thrustSigned * 0.35, -0.65, 0.65),
    walk, proboscis_extend: proboscis,
  }
  const components: Record<string, ComponentSplit> = {
    turn: {
      connectome: turnConn, interface_total: turnIface,
      interface_odor: turnOdor, interface_learned: turnLearned,
      interface_vision: turnVision,
      interface_vision_center: turnCenter,
      interface_bitter: turnBitter,
      pre_clamp_total: turnPre, total_raw: turn,
      ...shares(turnConn, turnIface),
    },
    escape: {
      connectome: escapeConn, interface_total: escapeLooming,
      interface_looming: escapeLooming,
      population_mean: g('escape_jump'),
      baseline_subtracted: escapeBaseline, gain: escapeGain,
      pre_clamp_total: escapePre, total_raw: escape,
      ...shares(escapeConn, escapeLooming),
    },
    thrust: {
      connectome: thrustConn, interface_total: thrustBitter,
      interface_bitter: thrustBitter,
      pre_clamp_total: thrustPre, total_raw: thrustSigned,
      ...shares(thrustConn, thrustBitter),
    },
    proboscis_extend: {
      connectome: proboscisConn, interface_total: probIface,
      interface_feeding: probFeeding, interface_sweet: probSweet,
      interface_bitter: probBitter,
      pre_clamp_total: proboscisConn + probIface,
      total_raw: proboscis,
      ...shares(proboscisConn, probIface),
    },
  }
  return { commands, components }
}

/** decoder.CommandFilter: EMA low-pass then output deadband. */
export class CommandFilter {
  private state: Record<string, number> | null = null
  reset(): void { this.state = null }
  update(commands: Commands, dt: number): Commands {
    if (dt <= 0) throw new Error('dt must be > 0')
    const keys = Object.keys(FILTER_TAU_S)
    const raw: Record<string, number> = {}
    for (const k of keys) raw[k] = commands[k] ?? 0
    if (this.state === null) {
      this.state = { ...raw }
    } else {
      for (const k of keys) {
        const alpha = 1 - Math.exp(-dt / FILTER_TAU_S[k])
        this.state[k] += alpha * (raw[k] - this.state[k])
      }
    }
    const smoothed: Record<string, number> = {}
    for (const k of keys) {
      const v = this.state[k]
      smoothed[k] = Math.abs(v) < (FILTER_DEADBAND[k] ?? 0) ? 0 : v
    }
    const turn = clamp(smoothed.turn)
    const thrustSigned = clamp(smoothed.thrust_signed)
    return {
      ...commands,
      turn,
      left_turn: clamp01(-turn), right_turn: clamp01(turn),
      thrust: clamp01(thrustSigned), thrust_signed: thrustSigned,
      escape: clamp01(smoothed.escape),
      climb: clamp(smoothed.climb), dive: clamp01(-thrustSigned),
      pitch: clamp(-thrustSigned * 0.35, -0.65, 0.65),
      walk: clamp01(smoothed.walk),
      proboscis_extend: clamp01(smoothed.proboscis_extend),
    }
  }
}

/* ---------------- sensory channel injection ---------------- */

const CHANNEL_PARENT: Record<string, string> = {
  vision_left: 'vision', vision_center: 'vision',
  vision_right: 'vision', looming: 'vision',
  odor_left: 'olfaction', odor_right: 'olfaction',
}
const MODALITIES = ['vision', 'olfaction', 'mechanosensory',
  'gustatory', 'thermosensory', 'hygrosensory']

export interface ShuffleReport {
  seed: number
  /** Leftover duplicate (post,pre) pairs after repair (0 expected). */
  duplicatePairs: number
  selfLoops: number
  repaired: number
}

/**
 * The rate simulation over one pack. Owns the persistent activation
 * vector (server Phase 1 semantics), silencing, the optional
 * sign-preserving shuffle control, and all readouts.
 */
export class RateSim {
  readonly pack: ConnectomePack
  /** E/I-weighted effective weights, Float64, parallel to CSR slots.
   *  Rebuilt when the shuffle toggles (slots keep their weights;
   *  only pre endpoints permute, so this array itself is invariant
   *  under the shuffle — indices change, weights do not). */
  private weights: Float64Array
  /** Live pre-endpoint array: pack.indices, or its shuffled copy. */
  indices: Uint16Array
  activation: Float64Array
  private next: Float64Array
  private input: Float64Array
  private silenced = new Set<number>()
  private sensoryByModality = new Map<string, number[]>()
  private motorByAction = new Map<string, number[]>()
  private motorByActionSide = new Map<string, number[]>()
  private pools = new Map<string, number[]>()
  shuffle: ShuffleReport | null = null
  warmedUp = false

  constructor(pack: ConnectomePack) {
    this.pack = pack
    this.indices = pack.indices
    this.weights = new Float64Array(pack.edges)
    for (let post = 0; post < pack.n; post++) {
      const d = pack.denom[post]
      for (let k = pack.indptr[post]; k < pack.indptr[post + 1]; k++) {
        const w = d === 0 ? 0 : pack.counts[k] / d
        this.weights[k] = (w >= 0 ? EXCITATORY_GAIN
          : RATE_INHIBITORY_GAIN) * w
      }
    }
    this.activation = new Float64Array(pack.n)
    this.next = new Float64Array(pack.n)
    this.input = new Float64Array(pack.n)
    const push = (m: Map<string, number[]>, key: string, i: number) => {
      const list = m.get(key)
      if (list) list.push(i)
      else m.set(key, [i])
    }
    for (let i = 0; i < pack.n; i++) {
      const meta = neuronMeta(pack, i)
      if (meta.role === 'sensory') {
        push(this.sensoryByModality, meta.modality, i)
      }
      if (meta.role === 'motor' && meta.action) {
        push(this.motorByAction, meta.action, i)
        push(this.motorByActionSide,
          `${meta.action}:${meta.side || 'unknown'}`, i)
      }
      // causality.py named pools
      if (meta.modality === 'gustatory') push(this.pools, 'gustatory', i)
      if (meta.modality === 'odor_left') push(this.pools, 'orn_left', i)
      else if (meta.modality === 'odor_right') {
        push(this.pools, 'orn_right', i)
      }
      if (meta.name === 'LPLC2') push(this.pools, 'lplc2', i)
      else if (meta.name === 'LC4' && meta.side === 'left') {
        push(this.pools, 'lc4_left', i)
      } else if (meta.name === 'LC4' && meta.side === 'right') {
        push(this.pools, 'lc4_right', i)
      }
      if (meta.name === 'DNp01') push(this.pools, 'dnp01', i)
      if ((meta.name === 'DNa01' || meta.name === 'DNa02') &&
          meta.side === 'left') push(this.pools, 'dna_left', i)
      if ((meta.name === 'DNa01' || meta.name === 'DNa02') &&
          meta.side === 'right') push(this.pools, 'dna_right', i)
      // 2027-01-02 odor/optic audit pools (pack v2 annotations).
      // ALPN is a measured trace pool, NOT a steering readout:
      // it lateralises one-sided odor but fails bilateral
      // gradients (docs/odor-lateralisation-audit.md).
      if (meta.cellClass === 'ALPN' && meta.side === 'left') {
        push(this.pools, 'alpn_left', i)
      } else if (meta.cellClass === 'ALPN' && meta.side === 'right') {
        push(this.pools, 'alpn_right', i)
      }
      if (meta.superClass === 'ol_intrinsic' && meta.side === 'left') {
        push(this.pools, 'ol_intrinsic_left', i)
      } else if (meta.superClass === 'ol_intrinsic' &&
          meta.side === 'right') {
        push(this.pools, 'ol_intrinsic_right', i)
      }
      if (meta.name.startsWith('Tm') && meta.side === 'left') {
        push(this.pools, 'tm_left', i)
      } else if (meta.name.startsWith('Tm') && meta.side === 'right') {
        push(this.pools, 'tm_right', i)
      }
      if (meta.action === 'flight') push(this.pools, 'flight_dn', i)
      else if (meta.action === 'turn_left') {
        push(this.pools, 'turn_left_pool', i)
      } else if (meta.action === 'turn_right') {
        push(this.pools, 'turn_right_pool', i)
      } else if (meta.action === 'escape_jump') {
        push(this.pools, 'escape_pool', i)
      }
    }
  }

  reset(): void {
    this.activation.fill(0)
    this.warmedUp = false
  }

  /** Silence by neuron id (graph-level ablation, as Python). Unknown
   *  ids throw — a typo must never read as a successful ablation. */
  setSilenced(ids: Iterable<string>): void {
    const next = new Set<number>()
    for (const id of ids) {
      const idx = this.pack.indexById.get(String(id))
      if (idx === undefined) throw new Error(`unknown silenced neuron ${id}`)
      next.add(idx)
    }
    this.silenced = next
    for (const i of next) this.activation[i] = 0
  }
  silencedIds(): string[] {
    return [...this.silenced].map(i => String(this.pack.ids[i]))
  }

  /**
   * One-seed sign-preserving shuffle control (client analogue of
   * flybrain/shuffle_bench.py, with one stated difference): pre
   * endpoints permute only within their sign class, so every slot
   * keeps its signed weight AND excitatory slots keep excitatory
   * presynaptic neurons (Dale-consistent by construction). In/out
   * degree and the weight multiset are preserved exactly;
   * duplicate/self-loop pairs are repaired by endpoint swaps and
   * any leftovers are counted in the report, never hidden.
   * seed=null restores the real wiring.
   */
  setShuffle(seed: number | null): ShuffleReport | null {
    if (seed === null) {
      this.indices = this.pack.indices
      this.shuffle = null
      this.reset()
      return null
    }
    const pack = this.pack
    const rng = mulberry32(seed >>> 0)
    const indices = new Uint16Array(pack.indices)
    for (const sign of [1, -1] as const) {
      const slots: number[] = []
      for (let k = 0; k < pack.edges; k++) {
        if ((pack.counts[k] >= 0 ? 1 : -1) === sign) slots.push(k)
      }
      // Fisher-Yates over the endpoints of this sign class.
      for (let i = slots.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1))
        const a = slots[i], b = slots[j]
        const tmp = indices[a]; indices[a] = indices[b]; indices[b] = tmp
      }
    }
    // Repair self-loops / duplicate (post,pre) pairs by swapping
    // endpoints with a random same-sign donor slot (sign-preserving).
    const postOf = new Uint16Array(pack.edges)
    for (let post = 0; post < pack.n; post++) {
      for (let k = pack.indptr[post]; k < pack.indptr[post + 1]; k++) {
        postOf[k] = post
      }
    }
    const code = (k: number) => postOf[k] * pack.n + indices[k]
    const codeCount = new Map<number, number>()
    for (let k = 0; k < pack.edges; k++) {
      codeCount.set(code(k), (codeCount.get(code(k)) ?? 0) + 1)
    }
    const isBad = (k: number) =>
      postOf[k] === indices[k] || (codeCount.get(code(k)) ?? 0) > 1
    const bad: number[] = []
    for (let k = 0; k < pack.edges; k++) if (isBad(k)) bad.push(k)
    let repaired = 0
    for (const k of bad) {
      if (!isBad(k)) continue // fixed as a side effect of a swap
      const signK = pack.counts[k] >= 0
      for (let attempt = 0; attempt < 400; attempt++) {
        const j = Math.floor(rng() * pack.edges)
        if (j === k || postOf[j] === postOf[k] ||
            indices[j] === indices[k] || isBad(j) ||
            (pack.counts[j] >= 0) !== signK) continue
        const newK = postOf[k] * pack.n + indices[j]
        const newJ = postOf[j] * pack.n + indices[k]
        if (postOf[k] === indices[j] || postOf[j] === indices[k] ||
            codeCount.has(newK) || codeCount.has(newJ) ||
            newK === newJ) continue
        for (const c of [code(k), code(j)]) {
          const left = (codeCount.get(c) ?? 1) - 1
          if (left <= 0) codeCount.delete(c)
          else codeCount.set(c, left)
        }
        const tmp = indices[k]; indices[k] = indices[j]; indices[j] = tmp
        codeCount.set(newK, 1); codeCount.set(newJ, 1)
        repaired++
        break
      }
    }
    let duplicatePairs = 0, selfLoops = 0
    const recount = new Set<number>()
    for (let k = 0; k < pack.edges; k++) {
      if (postOf[k] === indices[k]) selfLoops++
      const c = code(k)
      if (recount.has(c)) duplicatePairs++
      else recount.add(c)
    }
    this.indices = indices
    this.shuffle = { seed, duplicatePairs, selfLoops, repaired }
    this.reset()
    return this.shuffle
  }

  /** connectome.sensory_from_channels: channel -> input vector.
   *  Exact channel-labelled populations win; vision_center drives
   *  both vision sides on this extract (no centre population). */
  injectChannels(channels: Channels): number {
    this.input.fill(0)
    let injected = 0
    const put = (list: number[] | undefined, v: number) => {
      if (!list) return
      const value = clamp01(v)
      for (const i of list) {
        if (value > this.input[i]) {
          if (this.input[i] === 0 && value > 0) injected++
          this.input[i] = value
        }
      }
    }
    for (const [ch, v] of Object.entries(channels)) {
      const exact = this.sensoryByModality.get(ch)
      if (exact) { put(exact, v); continue }
      if (ch === 'vision_center' &&
          (this.sensoryByModality.has('vision_left') ||
           this.sensoryByModality.has('vision_right'))) {
        put(this.sensoryByModality.get('vision_left'), v)
        put(this.sensoryByModality.get('vision_right'), v)
        continue
      }
      const parentName = CHANNEL_PARENT[ch]
      if (parentName) {
        const parent = this.sensoryByModality.get(parentName)
        if (!parent || parent.length === 0) continue
        if (ch === 'looming') put(parent, v)
        else if (ch.startsWith('vision_')) {
          const third = Math.max(1, Math.floor(parent.length / 3))
          const part = ch === 'vision_left' ? parent.slice(0, third)
            : ch === 'vision_center'
              ? (parent.slice(third, 2 * third).length
                  ? parent.slice(third, 2 * third) : parent)
              : (parent.slice(2 * third).length
                  ? parent.slice(2 * third) : parent)
          put(part, v)
        } else {
          const half = Math.floor(parent.length / 2)
          put(ch === 'odor_left' ? parent.slice(0, half)
            : (parent.slice(half).length ? parent.slice(half) : parent), v)
        }
        continue
      }
      if (MODALITIES.includes(ch)) put(this.sensoryByModality.get(ch), v)
    }
    for (const i of this.silenced) this.input[i] = 0
    return injected
  }

  /** Advance `steps` rate steps on the current input vector.
   *  Summation order matches Python simulate() row by row. */
  step(steps: number): void {
    if (steps < 1) throw new Error('steps>=1')
    const { indptr } = this.pack
    const indices = this.indices
    const weights = this.weights
    const input = this.input
    let a = this.activation
    let nxt = this.next
    for (const i of this.silenced) a[i] = 0
    for (let s = 0; s < steps; s++) {
      for (let i = 0; i < this.pack.n; i++) {
        let sum = input[i]
        const end = indptr[i + 1]
        for (let k = indptr[i]; k < end; k++) {
          sum += weights[k] * a[indices[k]]
        }
        nxt[i] = DECAY * a[i] + (1 - DECAY) * Math.tanh(GAIN * sum)
      }
      for (const i of this.silenced) nxt[i] = 0
      const tmp = a; a = nxt; nxt = tmp
    }
    this.activation = a
    this.next = nxt
  }

  /** Server tick semantics: warm-up pre-roll on the first tick after
   *  construction/reset/shuffle, then 4 persistent steps. */
  tick(channels: Channels): { injected: number; warmupSteps: number } {
    const injected = this.injectChannels(channels)
    let warmupSteps = 0
    if (!this.warmedUp) {
      this.step(RATE_WARMUP_STEPS)
      warmupSteps = RATE_WARMUP_STEPS
      this.warmedUp = true
    }
    this.step(RATE_STEPS_PER_TICK)
    return { injected, warmupSteps }
  }

  private means(
    groups: Map<string, number[]>,
  ): Record<string, number> {
    const out: Record<string, number> = {}
    for (const [key, list] of groups) {
      let sum = 0
      for (const i of list) sum += this.activation[i]
      out[key] = list.length ? sum / list.length : 0
    }
    return out
  }

  population(): Record<string, number> {
    return this.means(this.motorByAction)
  }
  populationBySide(): Record<string, number> {
    return this.means(this.motorByActionSide)
  }
  poolMeans(): Record<string, { mean: number | null; count: number }> {
    const out: Record<string, { mean: number | null; count: number }> = {}
    for (const [key, list] of this.pools) {
      let sum = 0
      for (const i of list) sum += this.activation[i]
      out[key] = {
        mean: list.length ? sum / list.length : null,
        count: list.length,
      }
    }
    return out
  }

  diagnostics(): {
    maxAbs: number; meanAbs: number; saturatedFraction: number
  } {
    let maxAbs = 0, sum = 0, saturated = 0
    for (let i = 0; i < this.pack.n; i++) {
      const v = Math.abs(this.activation[i])
      if (v > maxAbs) maxAbs = v
      sum += v
      if (v > 0.95) saturated++
    }
    return {
      maxAbs,
      meanAbs: this.pack.n ? sum / this.pack.n : 0,
      saturatedFraction: this.pack.n ? saturated / this.pack.n : 0,
    }
  }

  /**
   * Top contributing edges (w*a_pre) + greedy strongest motor chain,
   * for the pathway graph. Computed from the live activation vector
   * and the live (possibly shuffled) wiring — labelled as such.
   */
  topPathways(topK = 14): {
    nodes: { id: string; role: string; label: string
             activation: number }[]
    edges: { pre: string; post: string; weight: number
             sign: 1 | -1; transmitter: string
             contribution: number }[]
    top_motor_chain: string[]
    caveat: string
    source: string
  } {
    const pack = this.pack
    const a = this.activation
    // Bounded selection: keep the topK by |contribution|.
    const best: { slot: number; post: number; contribution: number }[] = []
    let threshold = 0
    for (let post = 0; post < pack.n; post++) {
      const d = pack.denom[post]
      for (let k = pack.indptr[post]; k < pack.indptr[post + 1]; k++) {
        const w = d === 0 ? 0 : pack.counts[k] / d
        const contribution = w * a[this.indices[k]]
        const mag = Math.abs(contribution)
        if (best.length < topK || mag > threshold) {
          best.push({ slot: k, post, contribution })
          best.sort((x, y) =>
            Math.abs(y.contribution) - Math.abs(x.contribution))
          if (best.length > topK) best.length = topK
          threshold = best.length
            ? Math.abs(best[best.length - 1].contribution) : 0
        }
      }
    }
    const nodes = new Map<string, {
      id: string; role: string; label: string; activation: number
    }>()
    const addNode = (i: number) => {
      const meta = neuronMeta(pack, i)
      if (!nodes.has(meta.id)) {
        nodes.set(meta.id, {
          id: meta.id, role: meta.role,
          label: meta.modality || meta.action || meta.name || meta.id,
          activation: a[i],
        })
      }
    }
    const edges = best.map(({ slot, post, contribution }) => {
      const pre = this.indices[slot]
      addNode(pre); addNode(post)
      const d = pack.denom[post]
      const w = d === 0 ? 0 : pack.counts[slot] / d
      return {
        pre: String(pack.ids[pre]), post: String(pack.ids[post]),
        weight: w, sign: (pack.counts[slot] >= 0 ? 1 : -1) as 1 | -1,
        transmitter: neuronMeta(pack, pre).neurotransmitter,
        contribution,
      }
    })
    // Greedy chain: strongest motor neuron, then repeatedly the
    // strongest contributing incoming edge, up to 4 hops.
    let chainIdx: number[] = []
    let bestMotor = -1, bestMotorVal = -Infinity
    for (const list of this.motorByAction.values()) {
      for (const i of list) {
        if (a[i] > bestMotorVal) { bestMotorVal = a[i]; bestMotor = i }
      }
    }
    if (bestMotor >= 0) {
      chainIdx = [bestMotor]
      let current = bestMotor
      for (let hop = 0; hop < 4; hop++) {
        let bestPre = -1, bestMag = 0
        const d = pack.denom[current]
        for (let k = pack.indptr[current];
             k < pack.indptr[current + 1]; k++) {
          const w = d === 0 ? 0 : pack.counts[k] / d
          const mag = Math.abs(w * a[this.indices[k]])
          if (mag > bestMag) { bestMag = mag; bestPre = this.indices[k] }
        }
        if (bestPre < 0 || chainIdx.includes(bestPre)) break
        chainIdx.unshift(bestPre)
        current = bestPre
        if (neuronMeta(pack, current).role === 'sensory') break
      }
      for (const i of chainIdx) addNode(i)
    }
    return {
      nodes: [...nodes.values()],
      edges,
      top_motor_chain: chainIdx.map(i => String(pack.ids[i])),
      caveat: this.shuffle
        ? 'browser worker pathways on the SHUFFLED control wiring'
        : 'browser worker pathways from the live activation vector',
      source: 'browser_worker_top_pathways',
    }
  }
}
