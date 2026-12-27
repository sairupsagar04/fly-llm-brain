import { Suspense, lazy, useEffect, useRef } from 'react'
const FlyEnvironment = lazy(() => import('./components/scene/FlyEnvironment'))
import BrainBoard from './components/panel/BrainBoard'
import TacticalToolbar from './components/hud/TacticalToolbar'
import { connectBackend } from './services/api'
import { backendRef, simRef, useSimStore } from './store/useSimStore'
import { createSim } from './sim/engine'

/** ?freeze=1 pauses on load so screenshots are comparable. */
const freeze = new URLSearchParams(window.location.search).get('freeze') === '1'

export default function App() {
  const placement = useSimStore(s => s.placement)
  const state = useSimStore(s => s.state)
  const looming = useSimStore(s => s.sensory.looming)
  const source = useSimStore(s => s.source)
  const clientRef = useRef<ReturnType<typeof connectBackend> | null>(null)

  useEffect(() => {
    const client = connectBackend(
      p => {
        simRef.sim.pos = p.fly.pos
        simRef.sim.vel = p.fly.vel
        simRef.sim.heading = p.fly.rot[1]
        simRef.sim.pitch = p.fly.rot[0]
        simRef.sim.roll = p.fly.rot[2]
        simRef.sim.wing_speed = p.fly.wing_speed
        simRef.sim.state = p.state
        useSimStore.getState().setTelemetry(p)
      },
      s => {
        useSimStore.getState().setConnection(s)
        if (s === 'mock' && simRef.sim.time === 0) simRef.sim = createSim(11)
      },
      h => useSimStore.getState().setHealth(h),
    )
    clientRef.current = client
    backendRef.send = client.send
    if (freeze && !useSimStore.getState().paused) useSimStore.getState().togglePause()
    return () => { backendRef.send = null; client.close() }
  }, [])
  useEffect(() => { clientRef.current?.setSource(source) }, [source])

  // Peripheral threat vignette: edge pulse only during EVADING /
  // high looming, opacity scaled by the looming channel (10 Hz
  // telemetry — never per-frame React state).
  const threat = state === 'EVADING' ? Math.max(0.55, looming) : Math.max(0, looming - 0.55)

  return (
    <main className="fly-app">
      <section className="scene-frame flex-[8]" aria-label="3D outdoor fly environment">
        <Suspense fallback={<div className="loading-meadow">LOADING MEADOW…</div>}>
          <FlyEnvironment />
        </Suspense>
        <div className="hud-corners" aria-hidden><span /><span /><span /><span /></div>
        <div className="hud-reticle" aria-hidden />
        <div className={`threat-vignette${threat > 0 ? ' is-live' : ''}`}
          style={{ opacity: threat }} aria-hidden />
        <div className="plate title-plate">
          <span className="plate-name">OPEN MEADOW</span>
          {placement !== 'none' && <span className="plate-hint">click terrain → {placement}</span>}
        </div>
        <TacticalToolbar />
      </section>
      <aside className="rail flex-[2] min-w-[280px]" aria-label="Brain signal and LLM reasoning board">
        <BrainBoard />
      </aside>
    </main>
  )
}
