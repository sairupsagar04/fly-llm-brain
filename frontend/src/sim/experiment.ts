/** Giant-fiber experiment / validation / honesty panel types.
 * Backend (flybrain/experiment.py) is the source of truth; the
 * fallbacks below mirror it so panels render before /health lands.
 * Latency sim ms = ticks * 55.6 at 18 Hz -- NOT biological ms. */

export interface GfCellSummary {
  trials: number
  escape_probability: number | null
  latency_ticks_median: number | null
  latency_ticks_mean: number | null
  latency_ticks_sd: number | null
  latency_ticks_min: number | null
  latency_ticks_max: number | null
  latency_sim_ms_median: number | null
  peak_escape_connectome_mean: number | null
  peak_escape_interface_mean: number | null
}

export interface GfSummaryRow {
  ramp_ticks: number
  approach: string
  gf_intact: GfCellSummary
  gf_cut: GfCellSummary
  delta: {
    latency_ticks_median_cut_minus_intact: number | null
    peak_escape_connectome_cut_minus_intact: number
    peak_escape_interface_cut_minus_intact: number
    note: string
  }
}

export interface GfTrial {
  ramp_ticks: number
  condition: 'gf_intact' | 'gf_cut'
  seed: number
  looming_peak: number
  escaped: boolean
  latency_ticks: number | null
  latency_sim_ms: number | null
  peak_escape: number
  peak_escape_connectome: number
  peak_escape_interface: number
  final_escape: number
  final_escape_connectome: number
  final_escape_interface: number
}

export interface GfExperimentResult {
  kind: string
  brain_source: string
  gf_neurons: string[]
  mode: string
  tick_hz: number
  escape_threshold: number
  trials_per_cell: number
  protocol: string
  summary: GfSummaryRow[]
  trials: GfTrial[]
}

export interface GfExperimentState {
  progress?: { done: number; total: number } | null
  status: 'idle' | 'running' | 'done' | 'error'
  result: GfExperimentResult | null
  error: string | null
}

export interface ValidationRow {
  measure: string
  published: string
  source: string
  doi: string
  sim_key: string | null
  note: string
}

export interface HonestyInfo {
  title: string
  real: string[]
  made_up: string[]
}

export const VALIDATION_FALLBACK: ValidationRow[] = [
  { measure: 'Giant-fiber (short-mode) escape delay', published: '25–30 ms',
    source: 'von Reyn et al., Nat Neurosci 2014', doi: '10.1038/nn.3741',
    sim_key: 'gf_intact_latency',
    note: 'Measured in real flies. Sim latency is 18 Hz ticks (sim ms), a different timescale — compare intact-vs-cut direction, not absolute ms.' },
  { measure: 'Non-giant-fiber (long-mode) escape delay',
    published: '~45 ms (short mode ~8 ms faster on average)',
    source: 'von Reyn et al., Nat Neurosci 2014', doi: '10.1038/nn.3741',
    sim_key: 'gf_cut_latency',
    note: 'Cutting GF in real flies removes short-mode escapes; in the sim the labelled interface term still escapes — that gap is shown, not hidden.' },
  { measure: 'Looming jump timing vs angular size',
    published: 'Jump timing tracks looming angular size / time-to-collision',
    source: 'Fotowat et al., J Neurophysiol 2009', doi: '10.1152/jn.00073.2009',
    sim_key: 'speed_sweep',
    note: 'Sim looming is normalised proximity, not angular size; the sweep tests speed dependence only.' },
  { measure: 'LPLC2 = looming size, LC4 = looming speed into GF',
    published: 'LPLC2 encodes angular size, LC4 encodes angular velocity; GF sums both',
    source: 'Ache et al., Curr Biol 2019', doi: '10.1016/j.cub.2019.01.079',
    sim_key: 'extract_inputs',
    note: 'MaleCNS extract includes LPLC2/LC4 pools; size/speed tuning is not fitted in this rate model.' },
  { measure: 'Flying landing response delay', published: '~150 ms',
    source: 'Ache et al., Curr Biol 2019 (landing DNs)',
    doi: '10.1016/j.cub.2019.01.079', sim_key: null,
    note: 'No landing-DN readout in this sim; listed so the panel does not cherry-pick only matching rows.' },
]

export const HONESTY_FALLBACK: HonestyInfo = {
  title: 'What I made up',
  real: [
    'Connectome wiring from the shipped extract (MaleCNS v1.0, CC BY 4.0, DNp01 giant fiber + LPLC2/LC4 inputs).',
    'Sensory/motor action labels from dataset annotations (heuristic mapping).',
  ],
  made_up: [
    'Interface steering/escape terms (odor approach, vision avoid, looming floor) are hand-set and labelled not-connectome/not-biology. Most turn is interface — the connectome does not steer alone.',
    'Decoder calibration: population gains, E/I rebalancing and MaleCNS cruise escape baseline subtraction are interface calibration, not biology.',
    'Activity is modelled (rate/LIF abstraction); transmitter signs are predicted, not measured per synapse.',
    'Taste intensity drives the real 211-neuron MaleCNS gustatory pool; sweet/bitter valence, feeding and proboscis are modelled interface terms (no valence in annotations, no proboscis motor pool).',
    'Odor→food learning is a labelled Rescorla–Wagner weight (modelled plasticity), not mushroom-body learning.',
    'World, body physics, looming channel and trial variation are modelled; sim ticks are not biological milliseconds.',
    'LLM text is a grounded readout of sim state; it does not steer the fly.',
  ],
}

const CSV_FIELDS: (keyof GfTrial)[] = [
  'ramp_ticks', 'condition', 'seed', 'looming_peak', 'escaped',
  'latency_ticks', 'latency_sim_ms', 'peak_escape',
  'peak_escape_connectome', 'peak_escape_interface', 'final_escape',
  'final_escape_connectome', 'final_escape_interface',
]

export function experimentCsv(result: GfExperimentResult): string {
  const lines = [CSV_FIELDS.join(',')]
  for (const t of result.trials) {
    lines.push(CSV_FIELDS.map(k => {
      const v = t[k]
      return v === null || v === undefined ? '' : String(v)
    }).join(','))
  }
  return lines.join('\n') + '\n'
}

/** Sim-side value for a validation row, from the experiment summary. */
export function simValueForRow(
  row: ValidationRow, result: GfExperimentResult | null,
): string {
  if (!result) return 'run the GF experiment'
  const fast = result.summary[0]
  const slow = result.summary[result.summary.length - 1]
  if (!fast || !slow) return 'no trials'
  switch (row.sim_key) {
    case 'gf_intact_latency':
      return `modelled: median ${fast.gf_intact.latency_ticks_median} ticks (${fast.gf_intact.latency_sim_ms_median} sim ms) at fastest ramp`
    case 'gf_cut_latency':
      return `modelled: median ${fast.gf_cut.latency_ticks_median} ticks cut vs ${fast.gf_intact.latency_ticks_median} intact (Δ ${fast.delta.latency_ticks_median_cut_minus_intact} ticks)`
    case 'speed_sweep':
      return `modelled: intact median ${fast.gf_intact.latency_ticks_median} ticks (fast ramp) → ${slow.gf_intact.latency_ticks_median} ticks (slow ramp)`
    case 'extract_inputs':
      return `modelled: GF neurons ${result.gf_neurons.join(', ') || 'none'}; connectome escape peak ${fast.gf_intact.peak_escape_connectome_mean} vs interface ${fast.gf_intact.peak_escape_interface_mean}`
    default:
      return 'not modelled in this sim'
  }
}
