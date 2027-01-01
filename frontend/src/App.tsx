import { Suspense, lazy, useEffect, useRef, useState } from 'react'
const FlyEnvironment = lazy(() => import('./components/scene/FlyEnvironment'))
import BrainBoard from './components/panel/BrainBoard'
import TacticalToolbar from './components/hud/TacticalToolbar'
import MissionHud from './components/hud/MissionHud'
import CausalityHud from './components/hud/CausalityHud'
import StartHereHud from './components/hud/StartHereHud'
import DevMeter from './components/hud/DevMeter'
import { connectBackend } from './services/api'
import { decodeShareParams } from './sim/lab'
import { startConnectomeWorker } from './sim/connectome/client'
import {
  acceptBackendPayload, backendRef, isLocalDriving, poseBuffer,
  serverClock, simRef, useSimStore,
} from './store/useSimStore'

/** ?freeze=1 pauses on load so screenshots are comparable. */
const freeze = new URLSearchParams(window.location.search).get('freeze') === '1'

export default function App() {
  const placement = useSimStore(s => s.placement)
  const state = useSimStore(s => s.state)
  const looming = useSimStore(s => s.sensory.looming)
  const source = useSimStore(s => s.source)
  const connection = useSimStore(s => s.connection)
  const pendingChallenge = useSimStore(s => s.pendingChallenge)
  const controlMode = useSimStore(s => s.controlMode)
  const engineSource = useSimStore(s => s.engineSource)
  const workerStatus = useSimStore(s => s.workerStatus)
  const workerInfo = useSimStore(s => s.workerInfo)
  const shuffleSeed = useSimStore(s => s.shuffleSeed)
  const pureConnectome = useSimStore(s => s.pureConnectome)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const clientRef = useRef<ReturnType<typeof connectBackend> | null>(null)
  const autoStartedRef = useRef(false)
  const liveStartedRef = useRef(false)

  useEffect(() => {
    const client = connectBackend(
      p => {
        // Stale pre-reset tick already in flight when Reset was
        // clicked: drop it whole — pose, simRef and telemetry —
        // or it resurrects the old run over the immediate reset.
        if (!acceptBackendPayload(p)) return
        // Browser-owned modes (reflex / evolved MLP): the local engine
        // steers even with the backend connected. Backend ticks are
        // meta-only there — they must not overwrite the local pose,
        // pose buffer, or telemetry, or the mode flatlines at zero.
        if (isLocalDriving(useSimStore.getState())) {
          useSimStore.getState().setTelemetry(p)
          return
        }
        // Raw authoritative pose: logic (placement, threat targeting)
        // only. Rendering reads the interpolated visual pose instead.
        simRef.sim.pos = p.fly.pos
        simRef.sim.vel = p.fly.vel
        simRef.sim.heading = p.fly.rot[1]
        simRef.sim.pitch = p.fly.rot[0]
        simRef.sim.roll = p.fly.rot[2]
        simRef.sim.wing_speed = p.fly.wing_speed
        simRef.sim.state = p.state
        simRef.sim.time = Math.max(simRef.sim.time, p.tick / 18)
        simRef.sim.landed = p.state === 'LANDED'
        // Phase 1: timestamped tick into the interpolation buffer.
        // Server timestamp (when present) gives jitter-free spacing;
        // otherwise client receive time. Stale/out-of-order ticks are
        // discarded inside the buffer.
        poseBuffer.push({
          tMs: serverClock.map(p.serverTimeMs, performance.now()),
          pos: p.fly.pos, vel: p.fly.vel,
          heading: p.fly.rot[1], pitch: p.fly.rot[0], roll: p.fly.rot[2],
          wingSpeed: p.fly.wing_speed, seq: p.seq,
        })
        useSimStore.getState().setTelemetry(p)
      },
      s => {
        useSimStore.getState().setConnection(s)
        if (s === 'mock' || s === 'connecting') {
          // Backend no longer driving: drop buffered ticks so the
          // visual pose follows the browser sim / re-anchors cleanly
          // on reconnect instead of gliding from a stale pose.
          poseBuffer.clear()
          serverClock.reset()
        }
        // Never respawn the local sim on a backend->mock flap: the
        // local sim already mirrors the last backend pose (synced
        // per tick above), so mock flight continues from where the
        // fly actually is. Recreating it teleported the fly to
        // spawn whenever the socket dropped.
      },
      h => useSimStore.getState().setHealth(h),
      n => useSimStore.getState().setNeuronInspect(n),
    )
    clientRef.current = client
    backendRef.send = client.send
    if (freeze && !useSimStore.getState().paused) useSimStore.getState().togglePause()
    return () => { backendRef.send = null; client.close() }
  }, [])
  useEffect(() => { clientRef.current?.setSource(source) }, [source])
  // Browser connectome worker: starts loading the MaleCNS pack on
  // open so the fly is connectome-steered without the backend.
  // Reflex fallback steers (labelled) until the pack is ready.
  useEffect(() => {
    startConnectomeWorker((status, error) =>
      useSimStore.getState().setWorkerStatus(status, error))
  }, [])
  // Share-link replay: seed/scenario/brain/mode/engine/pure/
  // shuffle/data-hash decoded once on open; the challenge starts
  // when an engine that can run it is ready (below).
  useEffect(() => {
    const share = decodeShareParams(window.location.search)
    if (share.seed !== null || share.scenario !== null ||
        share.engine !== null || share.pure !== null ||
        share.shuffleSeed !== null || share.mode !== null) {
      useSimStore.getState().applyShare(share)
    }
  }, [])
  // Fly moving on open: once the link settles (live or browser
  // fallback), unpause — a previous session/viewer may have left
  // the shared backend paused. ?freeze=1 screenshots opt out.
  // A queued shared challenge then auto-starts on the live backend.
  useEffect(() => {
    if (freeze) return
    if (connection === 'connecting' && engineSource !== 'worker') return
    const st = useSimStore.getState()
    if (!autoStartedRef.current) {
      autoStartedRef.current = true
      st.ensureRunning()
    }
    const live = connection === 'connected' ||
      connection === 'connectome-only'
    if (live && !liveStartedRef.current) {
      liveStartedRef.current = true
      st.ensureRunning()
    }
    // Shared challenge starts once an engine can run it: worker
    // connectome ready, or backend live (auto mode). It never
    // waits indefinitely for a sleeping backend when the worker
    // is ready.
    const canRun = engineSource === 'worker' ||
      (live && engineSource === 'backend')
    if (canRun && pendingChallenge &&
        controlMode !== 'evolved_mlp' && controlMode !== 'reflex_baseline') {
      st.startChallenge(pendingChallenge.id, pendingChallenge.seed)
    }
  }, [connection, pendingChallenge, controlMode, engineSource])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return
      if (e.key === '`') useSimStore.getState().toggleDevMeter()
      if (e.key === 'Escape') useSimStore.getState().cancelPlacement()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Peripheral threat vignette: edge pulse only during EVADING /
  // high looming, opacity scaled by the looming channel (10 Hz
  // telemetry — never per-frame React state).
  const threat = state === 'EVADING' ? Math.max(0.55, looming) : Math.max(0, looming - 0.55)

  return (
    <main className="fly-app">
      <section className="scene-frame flex-[8]" aria-label="3D outdoor fly environment"
        onContextMenu={e => {
          // Right-click cancels an armed placement (hint says so);
          // otherwise leave the browser menu / orbit pan alone.
          if (useSimStore.getState().placement !== 'none') {
            e.preventDefault()
            useSimStore.getState().cancelPlacement()
          }
        }}>
        <Suspense fallback={<div className="loading-meadow">LOADING MEADOW…</div>}>
          <FlyEnvironment />
        </Suspense>
        <div className="hud-corners" aria-hidden><span /><span /><span /><span /></div>
        <div className="hud-reticle" aria-hidden />
        <div className={`threat-vignette${threat > 0 ? ' is-live' : ''}`}
          style={{ opacity: threat }} aria-hidden />
        <div className={`plate source-plate is-${engineSource}`}
          role="status" aria-label="Steering engine source">
          <span className="source-name">
            {engineSource === 'worker'
              ? 'CONNECTOME (browser worker)'
              : engineSource === 'backend'
                ? 'BACKEND CONNECTOME'
                : 'REFLEX FALLBACK'}
          </span>
          <span className="source-sub">
            {engineSource === 'worker'
              ? `MaleCNS ${workerInfo?.subtitle ?? '7,998 of ~165k neurons'}` +
                `${shuffleSeed !== null ? ` · SHUFFLED seed ${shuffleSeed}` : ''}` +
                `${pureConnectome ? ' · PURE (interface zeroed)' : ''}`
              : engineSource === 'backend'
                ? 'Python server steering · worker on standby'
                : workerStatus === 'loading'
                  ? 'worker pack loading — reflex steering meanwhile'
                  : workerStatus === 'error'
                    ? 'worker unavailable — reflex steering'
                    : 'reflex/MLP steering — not connectome'}
          </span>
        </div>
        <div className="plate title-plate">
          <span className="plate-name">OPEN MEADOW</span>
          {placement !== 'none' && (
            <span className="plate-hint">
              PLACE {placement.toUpperCase()} — move to preview · click to place
              {placement === 'threat' ? ' (spawns above the ring)' : ''}
              {' '}· Esc / right-click cancels
            </span>
          )}
        </div>
        <StartHereHud />
        <CausalityHud />
        <MissionHud />
        <DevMeter />
        <TacticalToolbar />
      </section>
      <aside className={`rail flex-[2] min-w-[280px]${drawerOpen ? ' is-open' : ''}`}
        aria-label="Brain signal and LLM reasoning board">
        <button type="button" className="drawer-handle"
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen(o => !o)}>
          <span className="drawer-grip" aria-hidden />
          Fly Connectome Lab — brain panel {drawerOpen ? '▾' : '▴'}
        </button>
        <BrainBoard />
      </aside>
    </main>
  )
}
