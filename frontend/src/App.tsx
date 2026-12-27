import { Suspense, lazy, useEffect, useRef } from 'react'
const FlyEnvironment = lazy(() => import('./components/scene/FlyEnvironment'))
import BrainBoard from './components/panel/BrainBoard'
import { connectBackend } from './services/api'
import { backendRef, simRef, useSimStore, type CameraMode, type ControlMode, type PlacementMode, type SourceMode } from './store/useSimStore'
import { createSim } from './sim/engine'

const btn = 'shrink-0 border border-[#17211c] bg-white px-2 py-1.5 font-mono text-[10.5px] font-bold text-[#17211c] hover:bg-[#17211c] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0e7c9c] cursor-pointer'
const btnActive = 'shrink-0 border border-[#17211c] bg-[#17211c] px-2 py-1.5 font-mono text-[10.5px] font-bold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0e7c9c] cursor-pointer'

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
  useEffect(() => {
    const client = connectBackend(
    p => {
      // Backend (Option B) drives the fly; keep local sim pose in sync for rendering.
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
    return () => { backendRef.send = null; client.close() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => { clientRef.current?.setSource(source) }, [source])

  const cams: [CameraMode, string][] = [['chase', 'Follow Fly'], ['orbit', 'Free Orbit'], ['pov', 'Fly-Eye POV']]
  const placeBtn = (mode: PlacementMode, label: string) => (
    <button key={mode} aria-pressed={placement === mode}
      className={placement === mode ? btnActive : btn}
      onClick={() => setPlacement(placement === mode ? 'none' : mode)}>
      {label}
    </button>
  )
  return (
    <main className="flex h-screen w-screen overflow-hidden bg-[#e9ede8]">
      <section className="relative min-w-0 flex-[8]" aria-label="3D outdoor fly environment">
        <Suspense fallback={<div className="flex h-full items-center justify-center font-mono text-sm">Loading meadow…</div>}>
          <FlyEnvironment />
        </Suspense>
        <div className="absolute left-3 top-3 flex items-center gap-2 border border-[#17211c] bg-white px-2.5 py-1.5 font-mono text-[11px] font-bold">
          <span>OPEN MEADOW</span>
          {placement !== 'none' && <span className="text-[#b96a1e]">click terrain → {placement}</span>}
          <button className="cursor-pointer underline decoration-dotted underline-offset-2" onClick={toggleLight}>
            {lightOn ? 'Sun on' : 'Sun low'}
          </button>
        </div>
        <div className="absolute right-3 top-3 flex border border-[#17211c] bg-white" role="group" aria-label="Camera mode">
          {cams.map(([m, label]) => (
            <button key={m} onClick={() => setCamera(m)} aria-pressed={cameraMode === m}
              className={`cursor-pointer px-2.5 py-1.5 font-mono text-[11px] font-bold focus-visible:outline-2 focus-visible:outline-[#0e7c9c] ${cameraMode === m ? 'bg-[#17211c] text-white' : 'hover:bg-[#e9ede8]'}`}>
              {label}
            </button>
          ))}
        </div>
        <div className="absolute left-3 top-14 flex flex-col gap-1">
          <div className="flex border border-[#17211c] bg-white" role="group" aria-label="Source">
            {([['auto', 'Auto'], ['live', 'Live backend'], ['mock', 'Browser fallback']] as [SourceMode, string][]).map(([m, label]) => (
              <button key={m} aria-pressed={source === m}
                onClick={() => useSimStore.getState().setSource(m)}
                className={`cursor-pointer px-2 py-1 font-mono text-[10.5px] font-bold ${source === m ? 'bg-[#17211c] text-white' : 'hover:bg-[#e9ede8]'}`}>
                {label}
              </button>
            ))}
          </div>
          <div className="flex border border-[#17211c] bg-white" role="group" aria-label="Control mode">
            {([['connectome_rate', 'Connectome (Rate)'], ['connectome_spiking', 'Connectome (Spiking)'],
               ['evolved_mlp', 'Evolved MLP'], ['reflex_baseline', 'Reflex Baseline']] as [ControlMode, string][]).map(([m, label]) => (
              <button key={m} aria-pressed={controlMode === m}
                onClick={() => useSimStore.getState().setControlMode(m)}
                className={`cursor-pointer px-2 py-1 font-mono text-[10.5px] font-bold ${controlMode === m ? 'bg-[#0e7c9c] text-white' : 'hover:bg-[#e9ede8]'}`}>
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="absolute bottom-3 left-1/2 flex max-w-[98%] -translate-x-1/2 flex-nowrap justify-start gap-1 overflow-x-auto pb-0.5">
          {placeBtn('food', '＋ Food')}
          {placeBtn('obstacle', '＋ Obstacle')}
          {placeBtn('threat', '＋ Threat')}
          <button className={btn} onClick={() => triggerThreat()}>⚠ Looming</button>
          <button className={btn} onClick={dropFood}>Drop food</button>
          <button className={btn} onClick={addObstacle}>+Obs</button>
          <button className={btn} onClick={removeObstacle}>−Obs</button>
          <button className={btn} onClick={togglePause}>{paused ? 'Resume' : 'Pause'}</button>
          <button className={btn} onClick={resetFly}>Reset</button>
        </div>
      </section>
      <aside className="min-w-[280px] flex-[2] border-l border-[#17211c]" aria-label="Brain signal and LLM reasoning board">
        <BrainBoard />
      </aside>
    </main>
  )
}
