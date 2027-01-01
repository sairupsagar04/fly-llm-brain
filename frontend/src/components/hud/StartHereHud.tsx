import { useState } from 'react'
import { useSimStore } from '../../store/useSimStore'
import {
  ONBOARDING_STEPS, ONBOARDING_STORAGE_KEY, onboardingProgress,
  type OnboardingStepId,
} from '../../sim/onboarding'
import { Button } from '../../ui/primitives'

function initiallyDismissed(): boolean {
  try {
    return window.localStorage.getItem(ONBOARDING_STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

/**
 * First-30-seconds panel: four viewer actions that falsify the
 * demo's claims live. Not a scripted tour — each button arms a
 * real control; outcomes are measured by the pipeline and can
 * fail. Dismissible (remembered), reopenable via START HERE.
 */
export default function StartHereHud() {
  const connection = useSimStore(s => s.connection)
  const controlMode = useSimStore(s => s.controlMode)
  const pureConnectome = useSimStore(s => s.pureConnectome)
  const gfCut = useSimStore(s => s.gfCut)
  const trialArm = useSimStore(s => s.trialArm)
  const [dismissed, setDismissed] = useState(initiallyDismissed)
  const [done, setDone] = useState<ReadonlySet<OnboardingStepId>>(
    new Set())
  const live = (connection === 'connected' ||
    connection === 'connectome-only') &&
    controlMode !== 'evolved_mlp' && controlMode !== 'reflex_baseline'
  const progress = onboardingProgress(done)

  const dismiss = () => {
    setDismissed(true)
    try {
      window.localStorage.setItem(ONBOARDING_STORAGE_KEY, '1')
    } catch { /* private mode: dismissal lasts this session */ }
  }
  const act = (id: OnboardingStepId) => {
    const st = useSimStore.getState()
    if (id === 'food') st.armTrial('food')
    else if (id === 'threat') st.armTrial('threat')
    else if (id === 'pure') st.togglePureConnectome()
    else st.toggleGfCut()
    setDone(prev => new Set(prev).add(id))
  }

  if (dismissed) {
    return (
      <button type="button" className="plate start-here-reopen"
        onClick={() => setDismissed(false)}
        aria-label="Open the Start here panel">
        START HERE
      </button>
    )
  }
  return (
    <div className="start-here plate" aria-label="Start here: try this sequence">
      <div className="mission-head">
        <span className="mission-kicker">START HERE — TRY THIS</span>
        <span className="causality-tick">
          {progress.done}/{progress.total}
        </span>
        <Button variant="ghost" onClick={dismiss}
          aria-label="Dismiss Start here panel">✕</Button>
      </div>
      <p className="mission-note">
        A real fly connectome extract (7,998 of ~165k neurons)
        plus a labelled hand-set interface term. Four actions,
        ~30 seconds, each one can prove a claim wrong:
      </p>
      <ol className="start-steps">
        {ONBOARDING_STEPS.map((s, idx) => {
          const needsBackend = s.id === 'food' || s.id === 'threat'
          const stateNote = s.id === 'pure'
            ? (pureConnectome ? ' · PURE ON' : '')
            : s.id === 'silence'
              ? (gfCut ? ' · DNp01 CUT' : '')
              : trialArm === s.id ? ' · click the meadow…' : ''
          return (
            <li key={s.id}
              className={done.has(s.id) ? 'is-done' : undefined}>
              <span className="start-step-n" aria-hidden>
                {done.has(s.id) ? '✓' : idx + 1}
              </span>
              <div>
                <p className="start-step-title">
                  {s.title}{stateNote}
                </p>
                <p className="mission-note">{s.detail}</p>
                <Button
                  active={(s.id === 'pure' && pureConnectome) ||
                    (s.id === 'silence' && gfCut) ||
                    trialArm === s.id}
                  disabled={needsBackend && !live}
                  onClick={() => act(s.id)}>
                  {s.actionLabel}
                </Button>
                {needsBackend && !live && (
                  <span className="mission-note">
                    {' '}needs live backend (waking…)
                  </span>
                )}
              </div>
            </li>
          )
        })}
      </ol>
      {progress.complete && (
        <p className="mission-note">
          Done. Now copy the decision story under the causality
          trace — measured numbers, honesty footer included.
        </p>
      )}
    </div>
  )
}
