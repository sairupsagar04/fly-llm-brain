/** Decision-story export: a plain-English, measured summary of the
 * current trial/tick for interviews and demos. Every number comes
 * from the live payload/trial state passed in — nothing is derived
 * from a model, and missing values are said to be missing. The
 * honesty footer is part of the export, not an optional extra:
 * a copied story must never read as "the connectome steered". */
import type { CausalityTrace, TrialState } from './causality'
import { fmt } from './causality'

export interface DecisionStoryInput {
  trial: TrialState
  causality: CausalityTrace | null
  engineSource: 'worker' | 'backend' | 'reflex'
  pureConnectome: boolean
  gfCut: boolean
  shuffleSeed: number | null
  /** Share/replay URL for this session, if the caller has one. */
  url?: string | null
}

const pct = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? 'not measured'
    : `${Math.round(v * 100)}%`

function splitSentence(
  label: string,
  split: CausalityTrace['components'][string] | undefined,
): string | null {
  if (!split) return null
  return `${label}: connectome ${pct(split.connectome_share)} ` +
    `(${fmt(split.connectome)}), hand-set interface term ` +
    `${pct(split.interface_share)} (${fmt(split.interface_total)}).`
}

export function buildDecisionStory(i: DecisionStoryInput): string {
  const t = i.trial
  const c = i.causality
  const lines: string[] = []
  lines.push('Fly-LLM-Brain — decision story (measured, one trial)')
  const brain = c?.brain_source
    ? c.brain_source === 'malecns'
      ? 'MaleCNS v1.0 extract (7,998 of ~165k neurons)'
      : c.brain_source
    : 'MaleCNS v1.0 extract (7,998 of ~165k neurons)'
  lines.push(`Brain: ${brain}. Steering engine: ${
    i.engineSource === 'worker' ? 'browser connectome worker'
      : i.engineSource === 'backend' ? 'Python backend connectome'
        : 'reflex fallback (NOT the connectome)'}.`)
  lines.push(`Mode: ${i.pureConnectome
    ? 'PURE connectome — interface term zeroed'
    : 'connectome + labelled interface term'}` +
    `${i.gfCut ? '; DNp01 giant fiber CUT (silenced in-graph)' : '; DNp01 intact'}` +
    `${i.shuffleSeed !== null
      ? `; shuffled-wiring control, seed ${i.shuffleSeed}` : ''}.`)

  if (t.phase === 'idle' || !t.kind) {
    lines.push('Trial: none run yet in this session — place food or ' +
      'a threat (viewer trial) and export again for measured numbers.')
  } else {
    lines.push(`Trial: ${t.kind} placed by ${
      t.source === 'random' ? 'seeded randomisation' : 'the viewer'}` +
      `${t.seed != null ? ` (seed ${t.seed})` : ' (no seed recorded)'}` +
      ` — outcome ${t.phase.toUpperCase()} after ` +
      `${t.elapsed_s.toFixed(1)}s` +
      `${t.timeout_s > 0 ? ` of ${t.timeout_s.toFixed(0)}s allowed` : ''}.`)
    if (t.reason) lines.push(`Outcome detail: ${t.reason}`)
    const m = t.metrics
    const bits: string[] = []
    if (m.response_latency_ticks != null) {
      bits.push(`response latency ${m.response_latency_ticks} ticks ` +
        `(sim ticks at 18 Hz, not biological ms)`)
    }
    if (m.min_distance_m != null) {
      bits.push(`closest approach ${fmt(m.min_distance_m)} m`)
    }
    if (m.displacement_m != null) {
      bits.push(`moved ${fmt(m.displacement_m)} m`)
    }
    if (m.contact) bits.push('contact occurred')
    if (bits.length) lines.push(`Measured: ${bits.join('; ')}.`)
    const p = m.peaks ?? {}
    if (p.escape != null || p.turn_abs != null) {
      lines.push(`Peak commands: escape ${fmt(p.escape)} ` +
        `(connectome ${fmt(p.escape_connectome)} / interface ` +
        `${fmt(p.escape_interface)}), |turn| ${fmt(p.turn_abs)} ` +
        `(connectome ${fmt(p.turn_connectome_abs)} / interface ` +
        `${fmt(p.turn_interface_abs)}).`)
    }
  }

  if (c) {
    lines.push(`Live tick ${c.tick}, state ${c.state}. ` +
      'Connectome vs interface split this tick:')
    for (const [label, key] of [
      ['Turn', 'turn'], ['Escape', 'escape'],
    ] as const) {
      const s = splitSentence(label, c.components[key])
      if (s) lines.push(`- ${s}`)
    }
    const dnp = c.pools.dnp01
    if (dnp) {
      lines.push(`DNp01 giant-fiber pool: mean ${fmt(dnp.mean)} ` +
        `across ${dnp.count} neurons${c.gf_cut ? ' [CUT]' : ''}.`)
    }
  } else {
    lines.push('Live causality trace: not available (backend trace ' +
      'absent) — no pool numbers are claimed here.')
  }

  lines.push('Honesty limits: wiring is real, activity is modelled, ' +
    'transmitters are predicted. Most steering sign/magnitude is ' +
    'the hand-set interface term, labelled as such — the ' +
    'connectome does not steer alone. Odor steering is ' +
    'interface-carried: under Dale-preserving shuffled nulls ' +
    '(N=200) odor lateralisation was not topology-carried ' +
    '(p≈0.43–0.54), while looming escape was (p=0.005).')
  if (i.url) lines.push(`Replay/share: ${i.url}`)
  return lines.join('\n')
}
