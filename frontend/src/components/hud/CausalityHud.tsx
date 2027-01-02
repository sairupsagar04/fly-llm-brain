import { useState } from 'react'
import { useSimStore, type TrialKind } from '../../store/useSimStore'
import { buildDecisionStory } from '../../sim/decisionStory'
import { fmt, splitLine, traceRows } from '../../sim/causality'
import { Button } from '../../ui/primitives'

const TRIAL_BUTTONS: readonly (readonly [TrialKind, string])[] = [
  ['food', 'Place food trial'],
  ['bitter', 'Place bitter trial'],
  ['threat', 'Place threat trial'],
  ['obstacle', 'Place obstacle trial'],
]

/**
 * Core demo layer: live causality trace + viewer-placed trials.
 * Every number is a backend payload value (sensor channel, named
 * pool population mean with neuron count, decoder connectome vs
 * interface split, filtered command). Trials place one stimulus
 * where the viewer clicks (or server-randomised) and measure the
 * outcome — failure/timeout render as measured failure. Missions
 * are demoted to the labelled guided tour below this panel.
 */
export default function CausalityHud() {
  const causality = useSimStore(s => s.causality)
  const trial = useSimStore(s => s.trial)
  const trialArm = useSimStore(s => s.trialArm)
  const connection = useSimStore(s => s.connection)
  const controlMode = useSimStore(s => s.controlMode)
  const experiment = useSimStore(s => s.experiment)
  const engineSource = useSimStore(s => s.engineSource)
  const pureConnectome = useSimStore(s => s.pureConnectome)
  const gfCut = useSimStore(s => s.gfCut)
  const shuffleSeed = useSimStore(s => s.shuffleSeed)
  const socialEnabled = useSimStore(s => s.socialEnabled)
  const socialShed = useSimStore(s => s.socialShed)
  const companion = useSimStore(s => s.companion)
  const [exportNote, setExportNote] = useState<string | null>(null)
  const story = () => buildDecisionStory({
    trial, causality, engineSource, pureConnectome, gfCut,
    shuffleSeed, url: window.location.href,
  })
  const copyStory = async () => {
    try {
      await navigator.clipboard.writeText(story())
      setExportNote('Decision story copied — paste it anywhere.')
    } catch {
      setExportNote('Copy blocked by the browser — use Download.')
    }
  }
  const downloadStory = () => {
    const blob = new Blob([story()], { type: 'text/plain' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `fly-decision-story-seed-${trial.seed ?? 'none'}.txt`
    a.click()
    URL.revokeObjectURL(a.href)
    setExportNote('Decision story downloaded (.txt).')
  }
  const { armTrial, randomTrial, stopTrial } = useSimStore.getState()
  const live = (connection === 'connected' ||
    connection === 'connectome-only') &&
    controlMode !== 'evolved_mlp' && controlMode !== 'reflex_baseline'
  const rows = causality ? traceRows(causality) : []
  const m = trial.metrics
  const peaks = m.peaks ?? {}
  const gfSummary = experiment.result?.summary
  const gfLast = gfSummary?.[gfSummary.length - 1]

  return (
    <div className="causality-hud plate" aria-label="Live causality trace and trials">
      <div className="mission-head">
        <span className="mission-kicker">LIVE CAUSALITY TRACE</span>
        <span className="causality-tick">
          {causality
            ? `tick ${causality.tick} · ${causality.brain_source} · ${causality.state}`
            : 'no backend trace'}
        </span>
      </div>
      {!live || !causality ? (
        <p className="mission-note">
          Trace needs the live connectome backend — browser fallback
          has no neuron pools, so none are faked here.
        </p>
      ) : (
        <div className="trace-rows">
          {rows.map(r => (
            <div key={r.id} className="trace-row">
              <span className="trace-sensor">{r.sensorLabel}</span>
              <span className="trace-arrow" aria-hidden>→</span>
              <span className="trace-pool">{r.poolLabel}</span>
              <span className="trace-arrow" aria-hidden>→</span>
              <span className="trace-motor">{r.motorLabel}</span>
              <span className="trace-split">{splitLine(r.split)}</span>
            </div>
          ))}
          <p className="mission-note">
            Interface = hand-set decoder term, not connectome, not
            biology. Where its share is high, it dominates that
            command — the graph does not steer alone.
          </p>
        </div>
      )}

      {socialEnabled && (
        <p className="mission-note" role="status">
          {socialShed
            ? 'Companion fly shed by performance guard (worker tick over budget) — toggle Social to retry.'
            : companion
              ? `Companion fly (same MaleCNS graph, modelled social sensing): ${companion.state}` +
                ` · ${companion.distanceM != null ? companion.distanceM.toFixed(1) + ' m' : '—'}` +
                ` · turn ${fmt(companion.turn)} (connectome ${companion.turnConnectomeShare != null ? Math.round(companion.turnConnectomeShare * 100) + '%' : '—'})` +
                ` · escape ${fmt(companion.escape)}`
              : 'Companion fly warming up in the worker…'}
        </p>
      )}
      <div className="trial-head">
        <span className="mission-kicker">VIEWER TRIAL</span>
        {trial.phase === 'running' && (
          <Button variant="danger" onClick={stopTrial}>Stop</Button>
        )}
      </div>
      <div className="mission-buttons" role="group"
        aria-label="Place a measured trial stimulus">
        {TRIAL_BUTTONS.map(([kind, label]) => (
          <Button key={kind} active={trialArm === kind} disabled={!live}
            onClick={() => armTrial(trialArm === kind ? null : kind)}>
            {label}
          </Button>
        ))}
        <Button variant="primary" disabled={!live} onClick={randomTrial}>
          Randomised trial
        </Button>
      </div>
      <p className="mission-note">
        {trialArm
          ? `Click anywhere in the meadow to place the ${trialArm}. ` +
            'Outcome is measured — it can fail.'
          : 'You place the stimulus; the pipeline decides. ' +
            'No scripted path, no score.'}
      </p>
      {trial.phase !== 'idle' && (
        <div className={`trial-readout is-${trial.phase}`} role="status">
          <p className="trial-title">
            {trial.kind} trial · {trial.source}
            {trial.seed != null ? ` · seed ${trial.seed}` : ''}
            {' · '}{trial.elapsed_s.toFixed(1)}s
            {trial.timeout_s > 0 ? ` / ${trial.timeout_s.toFixed(0)}s` : ''}
            {' · '}{trial.phase.toUpperCase()}
          </p>
          <p className="mission-metrics">
            dist {fmt(m.distance_m)} m · min {fmt(m.min_distance_m)} m
            {' · '}moved {fmt(m.displacement_m)} m
            {' · '}response {m.response_latency_ticks ?? '—'} ticks
            {' · '}GF {m.gf_cut ? 'cut' : 'intact'}
            {m.contact ? ' · CONTACT' : ''}
          </p>
          <p className="mission-metrics">
            peaks odor {fmt(peaks.odor)} · looming {fmt(peaks.looming)}
            {' · '}prox {fmt(peaks.prox)} · escape {fmt(peaks.escape)}
            {' '}(
            conn {fmt(peaks.escape_connectome)} / iface{' '}
            {fmt(peaks.escape_interface)})
            {' · '}|turn| {fmt(peaks.turn_abs)} (conn{' '}
            {fmt(peaks.turn_connectome_abs)} / iface{' '}
            {fmt(peaks.turn_interface_abs)})
          </p>
          {trial.reason && <p className="trial-reason">{trial.reason}</p>}
        </div>
      )}
      <div className="mission-buttons" role="group"
        aria-label="Export the measured decision story">
        <Button onClick={copyStory}>Copy decision story</Button>
        <Button onClick={downloadStory}>Download .txt</Button>
      </div>
      {exportNote && (
        <p className="mission-note" role="status">{exportNote}</p>
      )}
      <p className="mission-note">
        {gfLast
          ? `GF sweep (ramp ${gfLast.ramp_ticks}t): intact ` +
            `${gfLast.gf_intact.latency_ticks_median} ticks vs cut ` +
            `${gfLast.gf_cut.latency_ticks_median} ticks · Δ ` +
            `${gfLast.delta.latency_ticks_median_cut_minus_intact} ticks · ` +
            `interface unchanged. Full table in rail.`
          : 'GF intact-vs-cut latency: run the speed sweep in the ' +
            'rail for the measured delta.'}
      </p>
    </div>
  )
}
