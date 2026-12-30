import { useSimStore } from '../../store/useSimStore'
import {
  MISSION_BUTTONS, missionMetricLine, missionTimeFraction,
} from '../../sim/mission'
import { Button } from '../../ui/primitives'

/**
 * Mission Mode HUD: objective / stage / timer / score / outcome.
 * Backend owns the state machine and scoring (flybrain/missions.py);
 * this renders the streamed payload only. The point is visible
 * stimulus -> decision -> outcome instead of free-roam wandering:
 * every line here is a measured value from the same tick payload
 * the telemetry rail shows, and failure renders as failure.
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
  const banner = mission.phase === 'success' ? 'MISSION PASSED'
    : mission.phase === 'failed' ? 'MISSION FAILED'
    : mission.phase === 'complete' ? 'AUTO-DEMO COMPLETE'
    : mission.phase === 'between' ? 'NEXT MISSION…'
    : null
  const metricLine = missionMetricLine(mission)

  return (
    <div className="mission-hud plate" aria-label="Mission mode">
      <div className="mission-head">
        <span className="mission-kicker">MISSION MODE</span>
        {mission.demo && (
          <span className="mission-demo-tag">
            AUTO-DEMO {mission.demo_results.length}/
            {mission.demo_results.length + mission.demo_queue.length +
              (active ? 1 : 0)}
          </span>
        )}
        {active && (
          <Button variant="danger" onClick={stopMission}>Stop</Button>
        )}
      </div>
      <div className="mission-buttons" role="group"
        aria-label="Start a mission">
        {MISSION_BUTTONS.map(([id, label]) => (
          <Button key={id}
            active={mission.mission === id ||
              (id === 'demo' && mission.demo && active)}
            disabled={!canRun}
            onClick={() => startMission(id)}>
            {label}
          </Button>
        ))}
      </div>
      {!canRun && (
        <p className="mission-note">
          {browserOwned
            ? 'Missions run on the live connectome — switch mode ' +
              'from browser-owned to Connectome.'
            : 'Missions need the live backend (scoring is ' +
              'server-side). Waiting for connection…'}
        </p>
      )}
      {mission.phase === 'idle' && canRun && (
        <p className="mission-note">
          Pick a task: the fly must visibly find food, escape a
          threat, choose sugar over bitter, or fly the gates.
          Auto-demo runs all four for viewers.
        </p>
      )}
      {mission.phase !== 'idle' && (
        <>
          <div className="mission-title-row">
            <span className="mission-title">
              {mission.title ?? 'MISSION'}
            </span>
            <span className="mission-score">
              {mission.elapsed_s.toFixed(1)}s
              {mission.timeout_s > 0 &&
                ` / ${mission.timeout_s.toFixed(0)}s`}
              {' · '}SCORE {mission.score}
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
          {banner && (
            <div className={`mission-banner is-${mission.phase}`}
              role="status">
              <strong>{banner}</strong>
              {mission.reason && <span>{mission.reason}</span>}
            </div>
          )}
          {mission.demo_results.length > 0 && (
            <ul className="mission-results">
              {mission.demo_results.map((r, i) => (
                <li key={i} className={r.success ? 'is-pass' : 'is-fail'}>
                  {r.success ? '✓' : '✗'} {r.mission} — {r.time_s}s
                  {' · '}{r.score} pts
                </li>
              ))}
            </ul>
          )}
          <p className="mission-note">
            Scoring only: steering is the live sense→connectome→
            decoder pipeline (connectome + labelled interface
            term). Failure is shown, never scripted away.
          </p>
        </>
      )}
    </div>
  )
}
