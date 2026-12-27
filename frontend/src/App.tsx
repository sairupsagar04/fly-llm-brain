import { Suspense, lazy, useEffect } from 'react'
const FlyEnvironment = lazy(()=>import('./components/scene/FlyEnvironment'))
import BrainBoard from './components/panel/BrainBoard'
import { connectBackend } from './services/api'
import { simRef, useSimStore, type CameraMode } from './store/useSimStore'

const btn='border border-[#17211c] bg-white px-2.5 py-1.5 font-mono text-[11px] font-bold text-[#17211c] hover:bg-[#17211c] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0e7c9c] cursor-pointer'
export default function App(){
  const paused=useSimStore(s=>s.paused), cameraMode=useSimStore(s=>s.cameraMode), lightOn=useSimStore(s=>s.lightOn)
  const {addObstacle,removeObstacle,triggerThreat,dropFood,togglePause,resetFly,setCamera,toggleLight}=useSimStore.getState()
  useEffect(()=>connectBackend(
    p=>{ simRef.pos=p.fly.pos; simRef.vel=p.fly.vel; simRef.rot=p.fly.rot; simRef.wing_speed=p.fly.wing_speed; simRef.heading=p.fly.rot[1]; useSimStore.getState().setTelemetry(p) },
    s=>useSimStore.getState().setConnection(s),
  ),[])
  const cams:[CameraMode,string][]=[['orbit','Free Orbit'],['chase','Follow Fly'],['pov','Fly-Eye POV']]
  return <main className="flex h-screen w-screen overflow-hidden bg-[#e9ede8]">
    <section className="relative min-w-0 flex-[8]" aria-label="3D fly flight environment">
      <Suspense fallback={<div className="flex h-full items-center justify-center font-mono text-sm">Loading 3D arena…</div>}><FlyEnvironment/></Suspense>
      <div className="absolute left-3 top-3 border border-[#17211c] bg-white px-2.5 py-1.5 font-mono text-[11px] font-bold">LAB ARENA · 10 × 6.8 m</div>
      <div className="absolute right-3 top-3 flex border border-[#17211c] bg-white" role="group" aria-label="Camera mode">
        {cams.map(([m,label])=><button key={m} onClick={()=>setCamera(m)} aria-pressed={cameraMode===m}
          className={`cursor-pointer px-2.5 py-1.5 font-mono text-[11px] font-bold focus-visible:outline-2 focus-visible:outline-[#0e7c9c] ${cameraMode===m?'bg-[#17211c] text-white':'hover:bg-[#e9ede8]'}`}>{label}</button>)}
      </div>
      <div className="absolute bottom-3 left-1/2 flex max-w-[96%] -translate-x-1/2 flex-wrap justify-center gap-1.5">
        <button className={btn} onClick={addObstacle}>+ Obstacle</button>
        <button className={btn} onClick={removeObstacle}>− Obstacle</button>
        <button className={btn} onClick={triggerThreat}>Trigger Looming Threat</button>
        <button className={btn} onClick={dropFood}>Drop Food Source</button>
        <button className={btn} onClick={toggleLight}>{lightOn?'Light: On':'Light: Off'}</button>
        <button className={btn} onClick={togglePause}>{paused?'Resume':'Pause'}</button>
        <button className={btn} onClick={resetFly}>Reset Fly</button>
      </div>
    </section>
    <aside className="min-w-[280px] flex-[2] border-l border-[#17211c]" aria-label="Brain signal and LLM reasoning board">
      <BrainBoard/>
    </aside>
  </main>
}
