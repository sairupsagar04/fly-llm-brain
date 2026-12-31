import { useState } from 'react'
import { useSimStore } from '../../store/useSimStore'
import { Button, Notice, Section } from '../../ui/primitives'
import { CHALLENGES, buildShareUrl } from '../../sim/lab'
import { fmt } from '../../sim/causality'

/**
 * Fly Connectome Lab controls: challenge picker (existing
 * mission/trial controls), share-link replay (seed+scenario in URL
 * params), the pure-connectome toggle (labelled interface term
 * zeroed server-side), and the real-vs-shuffled benchmark panel.
 * All backend fields are optional — absent data renders as an
 * honest "not reported yet", never invented numbers.
 */
export default function LabPanel() {
  const connection = useSimStore(s => s.connection)
  const controlMode = useSimStore(s => s.controlMode)
  const challenge = useSimStore(s => s.challenge)
  const replaySeed = useSimStore(s => s.replaySeed)
  const pendingChallenge = useSimStore(s => s.pendingChallenge)
  const pureConnectome = useSimStore(s => s.pureConnectome)
  const shuffleBench = useSimStore(s => s.shuffleBench)
  const { startChallenge, togglePureConnectome } = useSimStore.getState()
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const live = (connection === 'connected' ||
    connection === 'connectome-only') &&
    controlMode !== 'evolved_mlp' && controlMode !== 'reflex_baseline'

  const shareUrl = typeof window !== 'undefined'
    ? buildShareUrl(window.location.href, replaySeed, challenge) : ''

  const copyShareLink = async () => {
    try {
      await navigator.clipboard.writeText(shareUrl)
      setCopyState('copied')
    } catch {
      // Clipboard denied (permissions/insecure context): the URL is
      // shown in the readonly field below for manual copy.
      setCopyState('failed')
    }
  }

  return (
    <>
      <Section label="Challenges" title="CHALLENGES">
        <div className="mission-buttons" role="group"
          aria-label="Pick a challenge">
          {CHALLENGES.map(c => (
            <Button key={c.id} active={challenge === c.id}
              disabled={!live}
              onClick={() => startChallenge(c.id)}>
              {c.label}
            </Button>
          ))}
        </div>
        <p className="fineprint">
          {CHALLENGES.find(c => c.id === challenge)?.blurb ??
            'Predator attack · Find food · Conflict (food + threat) — ' +
            'run on the existing mission controls, outcomes measured.'}
          {replaySeed != null ? ` · seed ${replaySeed}` : ''}
        </p>
        {pendingChallenge && (
          <Notice>
            Shared challenge “{pendingChallenge.id}”
            {pendingChallenge.seed != null
              ? ` (seed ${pendingChallenge.seed})` : ''} queued —
            starts automatically when the live backend connects.
          </Notice>
        )}
        {!live && !pendingChallenge && (
          <p className="fineprint">
            Challenges need the live connectome backend
            {controlMode === 'evolved_mlp' || controlMode === 'reflex_baseline'
              ? ' — switch from the browser-owned mode to Connectome.'
              : ' — waiting for connection…'}
          </p>
        )}
        <div className="scenario-row">
          <input value={shareUrl} readOnly aria-label="Share link (seed + scenario)"
            className="field" onFocus={e => e.target.select()} />
          <Button variant="primary" disabled={!challenge}
            onClick={copyShareLink}>
            {copyState === 'copied' ? 'Link copied ✓' : 'Copy share link'}
          </Button>
        </div>
        <p className="fineprint">
          {challenge
            ? 'Replay link: seed + scenario in the URL — opening it ' +
              'auto-starts the same challenge.'
            : 'Pick a challenge first; its seed + scenario go into the share link.'}
          {copyState === 'failed'
            ? ' Clipboard blocked — copy the field above manually.' : ''}
        </p>
      </Section>

      <Section label="Pure connectome" title="PURE CONNECTOME">
        <div className="scenario-row">
          <Button variant={pureConnectome ? 'danger' : 'primary'}
            active={pureConnectome} aria-pressed={pureConnectome}
            disabled={!live} onClick={togglePureConnectome}>
            {pureConnectome
              ? 'Pure connectome ON — interface term zeroed'
              : 'Pure connectome: OFF — turn on'}
          </Button>
        </div>
        <p className="fineprint">
          {pureConnectome
            ? 'Steering is connectome-only right now: the labelled ' +
              'hand-set interface term is zeroed server-side, so any ' +
              'behaviour left is what the connectome itself produces.'
            : 'Normal mode mixes connectome output with a labelled ' +
              'hand-set interface term. Pure mode zeroes that term — ' +
              'the honest test of what the connectome alone does.'}
          {!live ? ' Needs the live backend.' : ''}
        </p>
      </Section>

      <Section label="Real vs shuffled connectome"
        title="REAL vs SHUFFLED CONNECTOME">
        {shuffleBench ? (
          <>
            <table className="shuffle-table">
              <thead>
                <tr><th>metric</th><th>real</th><th>shuffled</th><th>Δ</th></tr>
              </thead>
              <tbody>
                {shuffleBench.rows.map(r => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td>{fmt(r.real)}</td>
                    <td>{fmt(r.shuffled)}</td>
                    <td className={r.delta != null && r.delta > 0
                      ? 'is-pass' : r.delta != null && r.delta < 0
                        ? 'is-fail' : ''}>
                      {r.delta == null ? '—'
                        : `${r.delta >= 0 ? '+' : ''}${r.delta.toFixed(2)}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="fineprint">
              Same decoder, shuffled connectome weights as control
              {shuffleBench.trials != null
                ? ` · ${shuffleBench.trials} trials` : ''}.
              {shuffleBench.note ? ` ${shuffleBench.note}` : ''}
            </p>
          </>
        ) : (
          <Notice tone="empty">
            No shuffled benchmark reported yet — backend has not sent
            shuffle_bench in health/payload. Nothing is estimated here.
          </Notice>
        )}
      </Section>
    </>
  )
}
