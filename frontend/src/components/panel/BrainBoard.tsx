import { Suspense, lazy, memo, useCallback, useEffect, useState } from 'react'
// Heavy rail panels (neuron lab graph/inspect/shuffle + mini
// graph) split out of the main bundle; the HUD + telemetry rail
// paint first, these stream in. Fallbacks say what is loading —
// no fake graph is shown meanwhile.
const LabPanel = lazy(() => import('./LabPanel'))
const ConnectomeMiniGraph = lazy(() => import('./ConnectomeMiniGraph'))
import {
  backendRef, derivePills, isBrowserOwnedMode, useSimStore, type ControlMode,
} from '../../store/useSimStore'
import { Bar, Button, Chip, Notice, Section, Segmented, Stat } from '../../ui/primitives'
import { tokens } from '../../ui/tokens'
import {
  HONESTY_FALLBACK, VALIDATION_FALLBACK, experimentCsv, simValueForRow,
  type GfExperimentState,
} from '../../sim/experiment'
import { curvePoints } from '../../sim/learning'

function Sparkline({ history }: { history: number[] }) {
  if (history.length < 2) {
    return <p className="fineprint">reward history appears after generation 1</p>
  }
  const w = 248, h = 34, pad = 4
  const min = Math.min(...history), max = Math.max(...history)
  const span = max - min || 1
  const pts = history.map((v, i) =>
    `${pad + (i / (history.length - 1)) * (w - pad * 2)},${h - pad - ((v - min) / span) * (h - pad * 2)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="sparkline" role="img"
      aria-label={`Best fitness per generation, latest ${history[history.length - 1].toFixed(1)}`}>
      <polyline points={pts} fill="none" stroke={tokens.meadow} strokeWidth={1.8} />
      <text x={pad} y={11} fontSize={8.5} fontFamily={tokens.mono} fill={tokens.muted}>
        best/gen {min.toFixed(1)} → {history[history.length - 1].toFixed(1)}
      </text>
    </svg>
  )
}


/** Memoised: telemetry publishes must not re-render this card (and
 *  restart/flicker its spinner) while scrolling -- it only changes
 *  when experiment/gfCut/live actually change. */
const GfSection = memo(function GfSection({ experiment, gfCut, live, onCsv }: {
  experiment: GfExperimentState; gfCut: boolean; live: boolean
  onCsv: () => void
}) {
  return (
<Section label="Giant fiber experiment" title="GIANT FIBER ESCAPE">
  <p className="fineprint">
    Looming speed sweep, intact vs “cut giant fiber” (DNp01 readout
    zeroed; labelled interface term unchanged, so Δ = connectome
    contribution only). Latency in 18 Hz sim ticks — not biological ms.
  </p>
  <div className="scenario-row">
    <Button variant={gfCut ? 'danger' : 'default'} active={gfCut}
      disabled={!live}
      onClick={() => useSimStore.getState().toggleGfCut()}>
      {gfCut ? 'GF CUT — restore' : 'Cut giant fiber'}
    </Button>
    <Button variant="primary" disabled={!live || experiment.status === 'running'}
      loading={experiment.status === 'running'}
      onClick={() => useSimStore.getState().runGfExperiment()}>
      {experiment.status === 'running'
        ? `Running… ${experiment.progress?.done ?? 0}/${experiment.progress?.total ?? 60}`
        : 'Run speed sweep'}
    </Button>
    <Button disabled={!experiment.result} onClick={onCsv}>
      CSV export
    </Button>
  </div>
  {experiment.status === 'error' && (
    <Notice tone="error">Experiment failed ({experiment.error ?? 'unknown'}) — sim unaffected.</Notice>
  )}
  {experiment.result && (
    <>
      <ul className="event-log" style={{ marginTop: 8 }}>
        {experiment.result.summary.map(row => (
          <li key={row.ramp_ticks}>
            ramp {row.ramp_ticks}t ({row.approach}): intact{' '}
            {row.gf_intact.latency_ticks_median}t · cut{' '}
            {row.gf_cut.latency_ticks_median}t · Δ{' '}
            {row.delta.latency_ticks_median_cut_minus_intact}t · esc{' '}
            {Math.round((row.gf_intact.escape_probability ?? 0) * 100)}%/
            {Math.round((row.gf_cut.escape_probability ?? 0) * 100)}% ·
            conn {row.gf_intact.peak_escape_connectome_mean}→
            {row.gf_cut.peak_escape_connectome_mean} · iface{' '}
            {row.gf_intact.peak_escape_interface_mean} (unchanged)
          </li>
        ))}
      </ul>
      <p className="fineprint">{experiment.result.protocol}</p>
    </>
  )}
</Section>
  )
})

export default function BrainBoard() {
  const tick = useSimStore(s => s.tick), seq = useSimStore(s => s.seq)
  const state = useSimStore(s => s.stableState.shown), llm = useSimStore(s => s.llm)
  const events = useSimStore(s => s.events), connection = useSimStore(s => s.connection)
  const sensory = useSimStore(s => s.sensory), training = useSimStore(s => s.training)
  const health = useSimStore(s => s.health)
  const backendMode = useSimStore(s => s.backendMode)
  const decoder = useSimStore(s => s.decoder)
  const decoderCalibration = useSimStore(s => s.decoderCalibration)
  const commandComponents = useSimStore(s => s.commandComponents)
  const controlMode = useSimStore(s => s.controlMode)
  const gfCut = useSimStore(s => s.gfCut)
  const experiment = useSimStore(s => s.experiment)
  const proboscisExtend = useSimStore(s => s.proboscisExtend)
  const learning = useSimStore(s => s.learning)
  const validation = health?.validation_panel ?? VALIDATION_FALLBACK
  const honesty = health?.honesty ?? HONESTY_FALLBACK
  const downloadCsv = useCallback(() => {
    if (!experiment.result) return
    const blob = new Blob([experimentCsv(experiment.result)],
      { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url; a.download = 'giant-fiber-experiment.csv'; a.click()
    URL.revokeObjectURL(url)
  }, [experiment.result])
  const [scenario, setScenario] = useState('')
  // Pending elapsed timer: text swap only (reduced-motion safe),
  // tabular via .fineprint; hosted lane runs 15-32s.
  const [nowMs, setNowMs] = useState(() => Date.now())
  const pending = llm.status === 'pending'
  useEffect(() => {
    if (!pending) return
    const id = setInterval(() => setNowMs(Date.now()), 500)
    return () => clearInterval(id)
  }, [pending])
  const pendingSecs = pending && llm.pending_since_ms
    ? Math.max(0, Math.floor((nowMs - llm.pending_since_ms) / 1000)) : null
  const llmProvider = health?.llm?.provider ?? health?.llm_provider ?? null
  const llmModel = health?.llm?.model ?? health?.ollama.model ?? null
  const stripMd = (s: string) => s.replace(/[*_`#>]+/g, '')
  const live = connection === 'connected' || connection === 'connectome-only'
  // Pills derive from payload LLM status + last-known health, never
  // from connection/health alone: a starved health poll or a mode
  // switch must not read as CONNECTOME-ONLY / LLM OFFLINE·PENDING.
  const engineSource = useSimStore(s => s.engineSource)
  const workerStatus = useSimStore(s => s.workerStatus)
  const workerInfo = useSimStore(s => s.workerInfo)
  const pills = derivePills(
    connection, llm, health, engineSource, workerStatus)
  return (
    <div className="ledger">
      <header className="ledger-header">
        <div className="ledger-title-row">
          <div>
            <h1>Fly-LLM-Brain</h1>
            <p className="ledger-sub">
              Fly Connectome Lab · MaleCNS extract: 7,998 of ~165k
              neurons · meadow
            </p>
          </div>
          <span className={`state-badge badge-${state}`}>{state}</span>
        </div>
        <div className="ledger-meta">
          <span className="status-pills">
            <span className={`status-pill ${pills.connCls}`}>{pills.connLabel}</span>
            <span className={`status-pill ${pills.llmCls}`}>{pills.llmLabel}</span>
          </span>
          <span>tick {tick}{seq !== null ? ` · seq ${seq}` : ''}</span>
        </div>
        <div className="mode-row">
          <Segmented label="Control mode" tone="accent" value={controlMode}
            onChange={m => useSimStore.getState().setControlMode(m)}
            options={[['connectome_rate', 'Connectome Rate'],
              ['connectome_spiking', 'Connectome Spiking'],
              ['evolved_mlp', 'Evolved MLP (No Reflexes)'],
              ['reflex_baseline', 'Reflex Baseline']] as
              readonly (readonly [ControlMode, string])[]} />
        </div>
        <p className="ledger-note">
          mode <b>{controlMode}</b>
          {backendMode && backendMode !== controlMode && <> · backend <b>{backendMode}</b></>}
          {health?.connectome && <> · {health.connectome.neurons} neurons / {health.connectome.edges} edges
            · {health.connectome.source_label}</>}
        </p>
        {isBrowserOwnedMode(controlMode) && (
          <p className="ledger-note">
            browser-owned mode — local {controlMode === 'reflex_baseline' ? 'reflex' : 'evolved MLP'}
            {' '}engine steering; backend telemetry does not drive pose/sensors here
          </p>
        )}
        {(health?.tick_ms != null || health?.ollama.model || health?.ollama.host) && (
          <p className="ledger-note break-anywhere">
            {health?.tick_ms != null && (
              <>tick {health.tick_ms.toFixed(1)}ms
                {health.tick_hz ? ` @ ${health.tick_hz}Hz` : ''} · </>)}
            {health?.ollama.model && <>llm {health.llm_provider ?? 'ollama'}:{health.ollama.model}</>}
            {health?.ollama.host && <> @ {health.ollama.host}</>}
          </p>
        )}
        {decoder && Object.keys(decoder).length > 0 && (
          <p className="ledger-note break-anywhere">
            decoder{' '}
            {Object.entries(decoder).slice(0, 8)
              .map(([k, v]) => `${k}=${Number(v.toPrecision(3))}`).join(' · ')}
            {Object.keys(decoder).length > 8 &&
              ` · +${Object.keys(decoder).length - 8} more`}
          </p>
        )}
        {decoderCalibration && Object.keys(decoderCalibration).length > 0 && (
          <p className="ledger-note break-anywhere">
            decoder calibration (interface gain, not biology){' '}
            {Object.entries(decoderCalibration).slice(0, 8)
              .map(([k, v]) => `${k}=${Number(v.toPrecision(3))}`).join(' · ')}
          </p>
        )}
        {commandComponents && Object.keys(commandComponents).length > 0 && (
          <p className="ledger-note break-anywhere">
            command components{' '}
            {Object.entries(commandComponents).slice(0, 8)
              .map(([k, v]) => `${k}=${Number(v.toPrecision(3))}`).join(' · ')}
          </p>
        )}
        {health?.warnings && health.warnings.length > 0 && (
          <p className="ledger-warn break-anywhere">
            {health.warnings.slice(0, 3).join(' · ')}
            {health.warnings.length > 3 && ` · +${health.warnings.length - 3} more`}
          </p>
        )}
        {health?.connectome?.attribution && (
          <p className="ledger-note">
            Brain data: {health.connectome.attribution} ·{' '}
            {health.connectome.license} · action labels are a documented
            heuristic, dynamics are a rate-model abstraction
          </p>
        )}
        {engineSource === 'worker' && (
          <p className="ledger-note">
            CONNECTOME (browser worker) steering —{' '}
            {workerInfo?.label ?? 'MaleCNS v1.0'} ·{' '}
            {workerInfo?.subtitle ?? '7,998 of ~165k neurons'}.
            Backend {live ? 'connected (standby)' : 'asleep'}; no
            server needed. LLM offline in worker mode.
          </p>
        )}
        {engineSource === 'reflex' && (
          <p className="ledger-warn">
            REFLEX FALLBACK — connectome not steering
            {workerStatus === 'loading'
              ? ' yet (worker pack loading)'
              : workerStatus === 'error'
                ? ' (worker unavailable)'
                : ''}; backend{' '}
            {live ? 'connected' : 'unreachable'}.
          </p>
        )}
      </header>

      <Suspense fallback={
        <p className="fineprint">Loading neuron lab…</p>}>
        <LabPanel />
      </Suspense>

      {(training.enabled || isBrowserOwnedMode(controlMode)) && (
      <Section label="Training"
        title={training.enabled ? `TRAINING ${training.speed}x` : 'LIVE'}>
        <div className="stat-grid">
          <Stat k="ep" v={training.episode} />
          <Stat k="gen" v={training.generation} />
          <Stat k="reward" v={training.reward.toFixed(1)} />
          <Stat k="success" v={`${Math.round(training.successRate * 100)}%`} />
          <Stat k="best" v={training.bestFitness.toFixed(1)} />
          <Stat k="mean" v={training.meanFitness.toFixed(1)} />
        </div>
        <div style={{ marginTop: 8 }}><Sparkline history={training.history} /></div>
        <p className="fineprint">MLP 8→10→4 · pop 12 · +1/s closing, +10 land, −5 hit</p>
      </Section>
      )}

      <Section label="Live neuron graph" title={<>LIVE NEURON GRAPH <span className="exc">— exc</span> <span className="inh">— inh</span></>}>
        <Suspense fallback={
          <p className="fineprint">Loading neuron graph…</p>}>
          <ConnectomeMiniGraph />
        </Suspense>
      </Section>

      <Section label="Sensors" title="SENSORS">
        <div className="sensor-bars">
          <Bar label="PROX L" v={sensory.vision_left} color={tokens.slate} />
          <Bar label="PROX C" v={sensory.vision_center} color={tokens.slate} />
          <Bar label="PROX R" v={sensory.vision_right} color={tokens.slate} />
          <Bar label="ODOR L" v={sensory.odor_left} color={tokens.amber} />
          <Bar label="ODOR R" v={sensory.odor_right} color={tokens.amber} />
          <Bar label="SWEET" v={sensory.taste_sweet ?? 0} color={tokens.amber} />
          <Bar label="BITTER" v={sensory.taste_bitter ?? 0} color={tokens.danger} />
          <Bar label="FEEDING" v={sensory.feeding ?? 0} color={tokens.amber} />
          <Bar label="PROBOSCIS" v={proboscisExtend} color={tokens.amber} />
          <Bar label="LOOMING" v={sensory.looming} color={tokens.danger} />
          <Bar label="GROUND" v={sensory.ground} color={tokens.brown} />
          <Bar label="LIGHT" v={sensory.light} color={tokens.amber} />
        </div>
      </Section>


      <GfSection experiment={experiment} gfCut={gfCut} live={live} onCsv={downloadCsv} />

      <Section label="Validation panel" title="VALIDATION — MODELLED VS MEASURED">
        <ul className="event-log">
          {validation.map(row => (
            <li key={row.measure}>
              <b>{row.measure}</b><br />
              measured: {row.published} ({row.source},{' '}
              <a href={`https://doi.org/${row.doi}`} target="_blank" rel="noreferrer">
                doi:{row.doi}</a>)<br />
              {simValueForRow(row, experiment.result)}<br />
              <span className="fineprint">{row.note}</span>
            </li>
          ))}
        </ul>
      </Section>

      <Section label="Associative learning" title="ODOR→FOOD LEARNING (MODELLED)">
        <p className="fineprint">
          Rescorla–Wagner associative weight (α={learning.alpha}):
          odor A paired with sugar, odor B unrewarded, then
          extinction. Modelled plasticity — not mushroom-body
          learning, not connectome output. Learned bias adds a
          bounded interface turn toward odor (max {learning.bias_max}).
        </p>
        <div className="scenario-row">
          <Button variant="primary" disabled={!live}
            onClick={() => useSimStore.getState().runLearning()}>
            Run conditioning (20+6)
          </Button>
          <Button disabled={!live}
            onClick={() => useSimStore.getState().resetLearning()}>
            Reset memory
          </Button>
        </div>
        <p className="mission-metrics">
          w(odor A) {learning.weights.odor_a?.toFixed(3) ?? '0.000'} ·
          w(odor B) {learning.weights.odor_b?.toFixed(3) ?? '0.000'} ·
          bias {learning.learned_odor_bias.toFixed(3)} ·
          trials {learning.history.length}
        </p>
        {learning.history.length >= 2 && (
          <svg viewBox="0 0 248 64" className="sparkline" role="img"
            aria-label="Learning curve: odor A weight rises with reward, decays in extinction; odor B stays near zero">
            <polyline points={curvePoints(learning.history, 'odor_a')}
              fill="none" stroke={tokens.meadow} strokeWidth={1.8} />
            <polyline points={curvePoints(learning.history, 'odor_b')}
              fill="none" stroke={tokens.muted} strokeWidth={1.2}
              strokeDasharray="3 2" />
            <text x={6} y={11} fontSize={8.5} fontFamily={tokens.mono}
              fill={tokens.muted}>
              w(A) rewarded → extinction · w(B) unrewarded
            </text>
          </svg>
        )}
      </Section>

      <Section label="What I made up" title="WHAT I MADE UP">
        <p className="fineprint"><b>Real:</b></p>
        <ul className="event-log">
          {honesty.real.map((line, i) => <li key={'r' + i}>{line}</li>)}
        </ul>
        <p className="fineprint"><b>Made up / modelled:</b></p>
        <ul className="event-log">
          {honesty.made_up.map((line, i) => <li key={'m' + i}>{line}</li>)}
        </ul>
      </Section>

      <Section title={<>LLM{llmModel ? ` (${llmProvider ?? 'llm'}:${llmModel})` : ''} · {llm.status}</>}>
        {llm.status === 'offline' && !pills.llmAvailable ? (
          <Notice>LLM offline — connectome running directly</Notice>
        ) : llm.status === 'pending' ? (
          <p className="llm-prompt">LLM {llm.kind ?? 'explain'} thinking
            {pendingSecs != null ? ` · ${pendingSecs}s elapsed` : ''}
            {' '}(async, sim continues; hosted lane can take 15–32s)…</p>
        ) : llm.status === 'ok' ? (
          <>
            <p className="llm-prompt">
              <span className="tag">PROMPT </span>{llm.prompt_summary}
            </p>
            <div className="chip-row">
              {Object.entries(llm.sensory_injection).map(([k, v]) => (
                <Chip key={k}>{k} <b>{Number(v).toFixed(2)}</b></Chip>
              ))}
              {llm.active_neurons.length > 0 && (
                <Chip dark>{llm.active_neurons.join(' · ')}</Chip>
              )}
            </div>
            <p className="llm-intent">{stripMd(llm.interpreted_intent)}</p>
            <p className="fineprint">latency {llm.latency_ms}ms · {llm.provenance}
              {llm.grounding ? ` · grounded: ${llm.grounding.validated ? 'validated' : 'LLM rejected, template used'} (snapshot tick ${llm.grounding.snapshot_tick ?? '—'})` : ''}</p>
          </>
        ) : (
          <p className="fineprint">
            LLM idle — event-driven only (scenario / Explain / major transition), never in the tick loop.
          </p>
        )}
        <div className="scenario-row">
          <input value={scenario} onChange={e => setScenario(e.target.value)}
            placeholder="Scenario for LLM…"
            aria-label="Scenario for LLM"
            className="field" />
          <Button variant="primary" disabled={!live || pending}
            onClick={() => backendRef.send?.({ type: 'run_scenario', scenario })}>
            Run
          </Button>
          <Button disabled={!live || pending}
            onClick={() => backendRef.send?.({ type: 'explain' })}>
            Explain state
          </Button>
        </div>
      </Section>

      <Section title="EVENT LOG">
        {events.length === 0
          ? <Notice tone="empty">No events yet — place food or trigger a looming threat.</Notice>
          : (
            <ul className="event-log">
              {events.map((e, i) => (
                <li key={`${e.epoch ?? 0}-${e.ord ?? e.tick + '-' + i}`}>{e.text}</li>
              ))}
            </ul>
          )}
      </Section>
    </div>
  )
}
