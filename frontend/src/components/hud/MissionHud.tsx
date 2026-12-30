import { useSimStore } from '../../store/useSimStore'
import {
  MISSION_BUTTONS, missionMetricLine, missionTimeFraction,
} from '../../sim/mission'
import { Button } from '../../ui/primitives'

/**
 * Guided tour (demoted Mission Mode): a labelled, scripted-stimulus
 * sequence for viewers who want the tour. Stimulus placement and
 * stage labels are scripted; steering is the live pipeline and
 * outcomes are measured. No score, no pass/fail banner — the core
 * demo is the causality trace + viewer trials above this panel.
 */
export default function MissionHud() {
  const mission = useSimStore(s => s.mission)
  const connection = useSimStore(s => s.connection)
  const controlMode = useSimStore(s => s.controlMode)
  const { startMission, stopMission } = useSimStore.getState()
  const backendLive = connection === 'connected' ||
    connection === 'connectome-only'
  const browserOwned = controlMode === 'evolved_mlp' ||
    controlMode === 'reflex_baseline'
  const canRun = backendLive && !browserOwned
  const active = mission.phase === 'running' ||
    mission.phase === 'between'
  const metricLine = missionMetricLine(mission)

  return (
    <details className="guided-tour plate" aria-label="Guided tour"
      open={mission.phase !== 'idle'}>
      <summary>
        GUIDED TOUR — scripted stimuli, live steering
        {mission.demo && active ? ' · running' : ''}
      </summary>
      <p className="mission-note">
        Optional tour only: stimulus placement/stages are scripted,
        steering is the live sense→connectome→decoder pipeline
        (connectome + labelled interface term), outcomes measured.
        For unscripted evidence use viewer trials above.
      </p>
      <div className="mission-buttons" role="group"
        aria-label="Start a guided tour leg">
        {MISSION_BUTTONS.map(([id, label]) => (
          <Button key={id}
            active={mission.mission === id ||
              (id === 'demo' && mission.demo && active)}
            disabled={!canRun}
            onClick={() => startMission(id)}>
            {label === '▶ Auto-demo' ? '▶ Full tour' : label}
          </Button>
        ))}
        {active && (
          <Button variant="danger" onClick={stopMission}>Stop</Button>
        )}
      </div>
      {!canRun && (
        <p className="mission-note">
          {browserOwned
            ? 'Tour runs on the live connectome — switch mode ' +
              'from browser-owned to Connectome.'
            : 'Tour needs the live backend. Waiting for connection…'}
        </p>
      )}
      {mission.phase !== 'idle' && (
        <>
          <div className="mission-title-row">
            <span className="mission-title">
              {mission.title ?? 'TOUR'}
            </span>
            <span className="mission-score">
              {mission.elapsed_s.toFixed(1)}s
              {mission.timeout_s > 0 &&
                ` / ${mission.timeout_s.toFixed(0)}s`}
            </span>
          </div>
          {mission.objective && (
            <p className="mission-objective">{mission.objective}</p>
          )}
          {active && (
            <>
              <div className="mission-timer" aria-hidden>
                <span style={{
                  width: `${missionTimeFraction(mission) * 100}%`,
                }} />
              </div>
              <p className="mission-stage">▸ {mission.stage}</p>
              {metricLine && (
                <p className="mission-metrics">{metricLine}</p>
              )}
              {mission.stimulus && (
                <p className="mission-note">
                  stimulus: {mission.stimulus}
                </p>
              )}
            </>
          )}
          {!active && mission.reason && (
            <p className="trial-reason">
              outcome ({mission.phase}): {mission.reason}
            </p>
          )}
          {mission.demo_results.length > 0 && (
            <ul className="mission-results">
              {mission.demo_results.map((r, i) => (
                <li key={i} className={r.success ? 'is-pass' : 'is-fail'}>
                  {r.success ? '✓' : '✗'} {r.mission} — {r.time_s}s
                  {r.reason ? ` · ${r.reason}` : ''}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </details>
  )
}
