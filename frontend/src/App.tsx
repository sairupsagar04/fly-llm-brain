import { Suspense, lazy, useEffect, useRef } from 'react'
const FlyEnvironment = lazy(() => import('./components/scene/FlyEnvironment'))
import BrainBoard from './components/panel/BrainBoard'
import { connectBackend } from './services/api'
import { backendRef, simRef, useSimStore, type CameraMode, type ControlMode, type PlacementMode, type SourceMode } from './store/useSimStore'
import { createSim } from './sim/engine'
import { Button, Segmented } from './ui/primitives'

/** Cumulative visual layers for review: ?layer=1..10 (default 10).
 *  ?freeze=1 pauses on load so layer screenshots are comparable. */
function layerClasses() {
  const q = new URLSearchParams(window.location.search)
  const raw = Number(q.get('layer') ?? 10)
  const n = Number.isFinite(raw) ? Math.min(10, Math.max(1, Math.trunc(raw))) : 10
  return {
    classes: Array.from({ length: n }, (_, i) => `layer-${i + 1}`).join(' '),
    freeze: q.get('freeze') === '1',
  }
}

export default function App() {
  const paused = useSimStore(s => s.paused)
  const cameraMode = useSimStore(s => s.cameraMode)
  const lightOn = useSimStore(s => s.lightOn)
  const placement = useSimStore(s => s.placement)
  const {
    addObstacle, removeObstacle, triggerThreat, dropFood,
    togglePause, resetFly, setCamera, toggleLight, setPlacement,
  } = useSimStore.getState()

  const source = useSimStore(s => s.source)
  const controlMode = useSimStore(s => s.controlMode)
  const clientRef = useRef<ReturnType<typeof connectBackend> | null>(null)
  const { classes, freeze } = layerClasses()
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => { clientRef.current?.setSource(source) }, [source])

  const cams: readonly (readonly [CameraMode, string])[] = [['chase', 'Follow Fly'], ['orbit', 'Free Orbit'], ['pov', 'Fly-Eye POV']]
  const placeBtn = (mode: PlacementMode, label: string) => (
    <Button key={mode} active={placement === mode}
      onClick={() => setPlacement(placement === mode ? 'none' : mode)}>
      {label}
    </Button>
  )
  return (
    <main className={`fly-app ${classes}`}>
      <section className="scene-frame" aria-label="3D outdoor fly environment">
        <Suspense fallback={<div className="loading-meadow">Loading meadow…</div>}>
          <FlyEnvironment />
        </Suspense>
        <div className="plate title-plate">
          <span className="plate-name">OPEN MEADOW</span>
          {placement !== 'none' && <span className="plate-hint">click terrain → {placement}</span>}
          <Button variant="ghost" onClick={toggleLight} aria-pressed={lightOn}>
            {lightOn ? 'Sun on' : 'Sun low'}
          </Button>
        </div>
        <div className="camera-stack">
          <Segmented label="Camera mode" value={cameraMode} options={cams} onChange={setCamera} />
        </div>
        <div className="spine">
          <Segmented label="Source" value={source} onChange={m => useSimStore.getState().setSource(m)}
            options={[['auto', 'Auto'], ['live', 'Live backend'], ['mock', 'Browser fallback']] as readonly (readonly [SourceMode, string])[]} />
          <Segmented label="Control mode" tone="accent" value={controlMode}
            onChange={m => useSimStore.getState().setControlMode(m)}
            options={[['connectome_rate', 'Connectome (Rate)'], ['connectome_spiking', 'Connectome (Spiking)'],
               ['evolved_mlp', 'Evolved MLP'], ['reflex_baseline', 'Reflex Baseline']] as readonly (readonly [ControlMode, string])[]} />
        </div>
        <div className="dock" aria-label="World actions">
          <div className="dock-group">
            <span className="dock-label">PLACE</span>
            {placeBtn('food', '+ Food')}
            {placeBtn('obstacle', '+ Obstacle')}
            {placeBtn('threat', '+ Threat')}
          </div>
          <div className="dock-group">
            <span className="dock-label">ACT</span>
            <Button variant="danger" onClick={() => triggerThreat()}>Looming</Button>
            <Button onClick={dropFood}>Drop food</Button>
            <Button onClick={addObstacle}>+Obs</Button>
            <Button onClick={removeObstacle}>−Obs</Button>
          </div>
          <div className="dock-group">
            <span className="dock-label">SIM</span>
            <Button onClick={togglePause}>{paused ? 'Resume' : 'Pause'}</Button>
            <Button onClick={resetFly}>Reset</Button>
          </div>
        </div>
      </section>
      <aside className="rail" aria-label="Brain signal and LLM reasoning board">
        <BrainBoard />
      </aside>
    </main>
  )
}
