import { useEffect, useState } from 'react'
import { useSimStore } from '../../store/useSimStore'
import { Button, Notice, Section, Segmented } from '../../ui/primitives'
import {
  BUILD_VERSION, CHALLENGES, buildShareUrl, formatPValue,
  parseNullResults,
  type EngineSelection, type NullResults,
} from '../../sim/lab'
import { fmt } from '../../sim/causality'

const fmtDist = (v: number) =>
  Number.isFinite(v) ? `${v.toFixed(2)} m` : '—'

/**
 * Fly Connectome Lab: engine selection (browser-worker connectome /
 * backend / reflex), challenges (backend missions or the identical
 * seeded client trials on the worker), pure-vs-interface
 * comparison, one-seed shuffle control, share-link replay, the
 * pure-connectome toggle, real-vs-shuffled benchmark, and the
 * null-results panel (/null-results.json, graceful when absent).
 */
export default function LabPanel() {
  const connection = useSimStore(s => s.connection)
  const controlMode = useSimStore(s => s.controlMode)
  const challenge = useSimStore(s => s.challenge)
  const replaySeed = useSimStore(s => s.replaySeed)
  const pendingChallenge = useSimStore(s => s.pendingChallenge)
  const pureConnectome = useSimStore(s => s.pureConnectome)
  const shuffleBench = useSimStore(s => s.shuffleBench)
  const engineSelection = useSimStore(s => s.engineSelection)
  const engineSource = useSimStore(s => s.engineSource)
  const workerStatus = useSimStore(s => s.workerStatus)
  const workerError = useSimStore(s => s.workerError)
  const workerInfo = useSimStore(s => s.workerInfo)
  const shuffleSeed = useSimStore(s => s.shuffleSeed)
  const shuffleReport = useSimStore(s => s.shuffleReport)
  const clientChallenge = useSimStore(s => s.clientChallenge)
  const compare = useSimStore(s => s.compare)
  const shareDataWarning = useSimStore(s => s.shareDataWarning)
  const {
    startChallenge, togglePureConnectome, setEngineSelection,
    setShuffleSeed, runCompare,
  } = useSimStore.getState()
  const [copyState, setCopyState] =
    useState<'idle' | 'copied' | 'failed'>('idle')
  const [nullResults, setNullResults] =
    useState<NullResults | null | 'loading'>('loading')

  useEffect(() => {
    let cancelled = false
    fetch('/null-results.json')
      .then(async r => {
        if (!r.ok) return null
        const text = await r.text()
        try {
          return parseNullResults(JSON.parse(text)) ?? null
        } catch {
          return null // SPA fallback HTML etc: not published yet
        }
      })
      .catch(() => null)
      .then(v => { if (!cancelled) setNullResults(v) })
    return () => { cancelled = true }
  }, [])

  const backendLive = connection === 'connected' ||
    connection === 'connectome-only'
  const canChallenge = engineSource === 'worker' ||
    (backendLive && engineSource === 'backend')
  const canPure = canChallenge

  const shareUrl = typeof window !== 'undefined'
    ? buildShareUrl(window.location.href, replaySeed, challenge, {
        brain: 'malecns', mode: controlMode, engine: engineSelection,
        pure: pureConnectome, shuffleSeed,
        dataHash: workerInfo?.hash ?? null, version: BUILD_VERSION,
      }) : ''

  const copyShareLink = async () => {
    try {
      await navigator.clipboard.writeText(shareUrl)
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
  }

  const compareSeed = replaySeed ?? 12345
  const compareChallenge = challenge ?? 'conflict'

  return (
    <>
      <Section label="Steering engine" title="STEERING ENGINE">
        <Segmented label="Steering engine" tone="accent"
          value={engineSelection}
          onChange={e => setEngineSelection(e)}
          options={[
            ['auto', 'Auto'],
            ['worker', 'Browser worker'],
            ['backend', 'Backend'],
            ['reflex', 'Reflex'],
          ] as readonly (readonly [EngineSelection, string])[]} />
        <p className="fineprint">
          {engineSource === 'worker'
            ? `CONNECTOME (browser worker) steering — MaleCNS ` +
              `${workerInfo?.subtitle ?? '7,998 of ~165k neurons'}, ` +
              `${workerInfo?.edges.toLocaleString() ?? '327,173'} edges, ` +
              `pack sha256 ${workerInfo?.hash ?? '…'}…, loaded in ` +
              `${workerInfo?.loadMs ?? '…'} ms. Same rate update + ` +
              'decoder as the Python backend (parity-tested).'
            : engineSource === 'backend'
              ? 'BACKEND CONNECTOME steering (Python server). ' +
                'Worker pack is loaded on standby; pick Browser ' +
                'worker to steer locally instead.'
              : workerStatus === 'loading'
                ? 'REFLEX FALLBACK steering while the worker pack ' +
                  'loads — the fly moves on open, then the ' +
                  'connectome takes over.'
                : workerStatus === 'error'
                  ? `REFLEX FALLBACK steering — worker unavailable ` +
                    `(${workerError ?? 'unknown error'}).`
                  : 'REFLEX FALLBACK steering (reflex/MLP, not ' +
                    'connectome).'}
        </p>
        <div className="scenario-row">
          <Button active={shuffleSeed !== null}
            aria-pressed={shuffleSeed !== null}
            disabled={workerStatus !== 'ready'}
            onClick={() => setShuffleSeed(
              shuffleSeed === null ? (replaySeed ?? 42) : null)}>
            {shuffleSeed === null
              ? 'Shuffle control: OFF — turn on (1 seed)'
              : `Shuffle control ON (seed ${shuffleSeed}) — restore real wiring`}
          </Button>
        </div>
        <p className="fineprint">
          {shuffleSeed === null
            ? 'One-seed sign-preserving shuffle: pre endpoints ' +
              'permute within sign class (degree + weight multiset ' +
              'preserved). If behaviour survives shuffling, it was ' +
              'not the specific wiring.'
            : shuffleReport
              ? `Shuffled wiring live: ${shuffleReport.repaired} ` +
                'duplicate/self-loop pairs repaired, ' +
                `${shuffleReport.duplicatePairs} duplicates / ` +
                `${shuffleReport.selfLoops} self-loops left. ` +
                'Behaviour now is the control, not the connectome.'
              : 'Applying shuffle in worker…'}
        </p>
        {shareDataWarning && <Notice>{shareDataWarning}</Notice>}
      </Section>

      <Section label="Challenges" title="CHALLENGES">
        <div className="mission-buttons" role="group"
          aria-label="Pick a challenge">
          {CHALLENGES.map(c => (
            <Button key={c.id} active={challenge === c.id}
              disabled={!canChallenge}
              onClick={() => startChallenge(c.id)}>
              {c.label}
            </Button>
          ))}
        </div>
        <p className="fineprint">
          {CHALLENGES.find(c => c.id === challenge)?.blurb ??
            'Predator · Find food · Conflict (predator + food) · ' +
            'Chase moving dot — seeded stimulus, measured outcome.'}
          {replaySeed != null ? ` · seed ${replaySeed}` : ''}
          {' · runs on '}
          {engineSource === 'worker'
            ? 'the browser-worker connectome'
            : engineSource === 'backend' ? 'the backend mission'
            : '— waiting for worker/backend'}
        </p>
        {pendingChallenge && (
          <Notice>
            Shared challenge “{pendingChallenge.id}”
            {pendingChallenge.seed != null
              ? ` (seed ${pendingChallenge.seed})` : ''} queued —
            starts when the worker connectome or backend is ready.
          </Notice>
        )}
        {clientChallenge && (
          <div className={`mission-banner is-${
            clientChallenge.phase === 'success' ? 'success'
            : clientChallenge.phase === 'failed' ? 'failed'
            : 'between'}`} role="status">
            <strong>
              {clientChallenge.id.toUpperCase()} · seed{' '}
              {clientChallenge.seed} ·{' '}
              {clientChallenge.phase === 'running'
                ? `${clientChallenge.elapsedS.toFixed(1)}s` +
                  (clientChallenge.timeoutS
                    ? ` / ${clientChallenge.timeoutS}s` : '')
                : clientChallenge.phase.toUpperCase()}
              {clientChallenge.pure ? ' · PURE' : ''}
            </strong>
            {clientChallenge.metrics && (
              <span>
                sugar {fmtDist(clientChallenge.metrics.minSugarDist)}
                {' · dot '}{fmtDist(clientChallenge.metrics.minDotDist)}
                {' · peak escape '}
                {clientChallenge.metrics.peakEscape.toFixed(2)}
                {' · peak feeding '}
                {clientChallenge.metrics.peakFeeding.toFixed(2)}
                {' · collisions '}
                {clientChallenge.metrics.collisions}
              </span>
            )}
            {clientChallenge.reason &&
              <span>{clientChallenge.reason}</span>}
          </div>
        )}
        <div className="scenario-row">
          <Button variant="primary"
            disabled={compare.status === 'running' ||
              workerStatus !== 'ready'}
            loading={compare.status === 'running'}
            onClick={() => runCompare(compareChallenge, compareSeed)}>
            {compare.status === 'running'
              ? `Comparing… ${compare.progress}`
              : `Pure vs interface: ${compareChallenge} (seed ${compareSeed})`}
          </Button>
        </div>
        {compare.status === 'done' && (
          <table className="shuffle-table">
            <thead>
              <tr>
                <th>{compare.challenge} seed {compare.seed}</th>
                <th>outcome</th><th>closest</th><th>peak esc</th>
              </tr>
            </thead>
            <tbody>
              {compare.rows.map(r => (
                <tr key={String(r.pure)}>
                  <td>{r.pure ? 'pure connectome' : 'with interface'}</td>
                  <td className={r.success ? 'is-pass' : 'is-fail'}>
                    {r.success ? 'SUCCESS' : 'fail'}
                  </td>
                  <td>{fmtDist(Math.min(
                    r.metrics.minSugarDist, r.metrics.minDotDist))}</td>
                  <td>{r.metrics.peakEscape.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {compare.status === 'done' && compare.rows.map(r => (
          <p key={String(r.pure)} className="fineprint">
            {r.pure ? 'pure' : 'interface'}: {r.reason} (
            {(r.wallMs / 1000).toFixed(1)}s compute)
          </p>
        ))}
        {compare.status === 'error' && (
          <Notice tone="error">
            Comparison failed ({compare.error}) — live sim unaffected.
          </Notice>
        )}
        <p className="fineprint">
          Pure vs interface reruns the same seeded challenge in a
          bench worker with the labelled interface steering terms
          on vs zeroed. Same stimulus, decoder and body — the gap
          is what the interface term carries.
        </p>
        <div className="scenario-row">
          <input value={shareUrl} readOnly
            aria-label="Share link (seed, scenario, brain, mode, engine, data hash)"
            className="field" onFocus={e => e.target.select()} />
          <Button variant="primary" disabled={!challenge}
            onClick={copyShareLink}>
            {copyState === 'copied' ? 'Link copied ✓' : 'Copy share link'}
          </Button>
        </div>
        <p className="fineprint">
          {challenge
            ? 'Replay link encodes seed + scenario + brain + mode + ' +
              'engine + pure/shuffle + pack data hash + build ' +
              'version — opening it replays the same trial.'
            : 'Pick a challenge first; its full replay state goes ' +
              'into the share link.'}
          {copyState === 'failed'
            ? ' Clipboard blocked — copy the field above manually.' : ''}
        </p>
      </Section>

      <Section label="Pure connectome" title="PURE CONNECTOME">
        <div className="scenario-row">
          <Button variant={pureConnectome ? 'danger' : 'primary'}
            active={pureConnectome} aria-pressed={pureConnectome}
            disabled={!canPure} onClick={togglePureConnectome}>
            {pureConnectome
              ? 'Pure connectome ON — interface term zeroed'
              : 'Pure connectome: OFF — turn on'}
          </Button>
        </div>
        <p className="fineprint">
          {pureConnectome
            ? 'Steering is connectome-only right now: the labelled ' +
              'hand-set interface term is zeroed, so any behaviour ' +
              'left is what the connectome itself produces. Expect ' +
              'odor approach to fail — that failure is the point.'
            : 'Normal mode mixes connectome output with a labelled ' +
              'hand-set interface term. Pure mode zeroes that term — ' +
              'the honest test of what the connectome alone does.'}
          {!canPure ? ' Needs the worker or live backend.' : ''}
        </p>
      </Section>

      <Section label="Null results" title="NULL RESULTS">
        {nullResults === 'loading' ? (
          <p className="fineprint">loading /null-results.json…</p>
        ) : nullResults ? (
          <>
            <table className="shuffle-table">
              <thead>
                <tr>
                  <th>test</th><th>effect</th><th>p</th><th>n</th>
                  <th>verdict</th>
                </tr>
              </thead>
              <tbody>
                {nullResults.rows.map(r => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td>{fmt(r.effect)}</td>
                    <td>{formatPValue(r.pValue)}</td>
                    <td>{r.n ?? '—'}</td>
                    <td>{r.verdict || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {nullResults.rows.filter(r => r.note).map(r => (
              <p key={r.label} className="fineprint">
                {r.label}: {r.note}
              </p>
            ))}
            <p className="fineprint">
              Negative/null findings, published as-is
              {nullResults.generated
                ? ` · generated ${nullResults.generated}` : ''}
              {nullResults.note ? ` · ${nullResults.note}` : ''}
            </p>
          </>
        ) : (
          <Notice tone="empty">
            No null results published yet — /null-results.json is
            absent or empty. Nothing is estimated here; negative
            results will appear verbatim when published.
          </Notice>
        )}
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
            shuffle_bench in health/payload. The one-seed shuffle
            control above runs locally in the worker meanwhile.
          </Notice>
        )}
      </Section>
    </>
  )
}
