import ConnectomeMiniGraph from './ConnectomeMiniGraph'
import { useSimStore } from '../../store/useSimStore'

const badge:Record<string,string>={CRUISING:'bg-[#2e7d5b] text-white',EVADING:'bg-[#e8a33d] text-black',ESCAPING:'bg-[#c63b32] text-white',APPROACHING:'bg-[#0e7c9c] text-white',HOVERING:'bg-[#5a6a5f] text-white'}
export default function BrainBoard(){
  const tick=useSimStore(s=>s.tick), state=useSimStore(s=>s.state), llm=useSimStore(s=>s.llm)
  const events=useSimStore(s=>s.events), connection=useSimStore(s=>s.connection), sensory=useSimStore(s=>s.sensory)
  return <div className="flex h-full flex-col overflow-y-auto bg-[#f7f8f5] text-[#17211c]">
    <header className="border-b border-[#17211c] p-3">
      <div className="flex items-start justify-between gap-2">
        <div><h1 className="text-[15px] font-bold leading-tight tracking-tight">Fly-LLM-Brain</h1>
        <p className="font-mono text-[10px] text-[#5a6a5f]">Drosophila · connectome + LLM</p></div>
        <span className={`px-2 py-1 font-mono text-[10px] font-bold ${badge[state]}`}>{state}</span>
      </div>
      <div className="mt-2 flex justify-between font-mono text-[11px]">
        <span>{connection==='connected'?'● Connected':'○ Mock Mode'}</span><span>tick {tick}</span>
      </div>
      {connection!=='connected' && <p className="mt-1 border border-[#b96a1e] bg-[#fdf3e3] px-2 py-1 font-mono text-[10px]">MOCK FEED — simulated telemetry, no backend/Ollama call.</p>}
    </header>
    <section className="border-b border-[#c9d2c6] p-3">
      <h2 className="mb-1 font-mono text-[11px] font-bold">CONNECTOME ACTIVITY</h2>
      <ConnectomeMiniGraph/>
      <p className="mt-2 font-mono text-[10px] leading-relaxed text-[#415047]">
        vis L {sensory.vision_left.toFixed(2)} · R {sensory.vision_right.toFixed(2)} · loom {sensory.looming.toFixed(2)} · odor {sensory.odor.toFixed(2)}
      </p>
    </section>
    <section className="border-b border-[#c9d2c6] p-3">
      <h2 className="mb-1 font-mono text-[11px] font-bold">LLM REASONING {connection==='connected'?'(qwen2.5-coder:3b)':'(mock translator)'}</h2>
      <p className="text-[12px] leading-snug"><span className="font-mono text-[10px] text-[#5a6a5f]">PROMPT </span>{llm.prompt_summary}</p>
      <pre className="mt-2 overflow-x-auto border border-[#17211c] bg-[#17211c] p-2 font-mono text-[10.5px] leading-relaxed text-[#cfe8d8]">{JSON.stringify({sensory_injection:llm.sensory_injection,active_neurons:llm.active_neurons,latency_ms:llm.latency_ms},null,1)}</pre>
      <p className="mt-2 text-[12px] leading-snug">{llm.interpreted_intent}</p>
      <p className="mt-1 text-[11px] leading-snug text-[#415047]">{llm.reasoning}</p>
    </section>
    <section className="p-3">
      <h2 className="mb-1 font-mono text-[11px] font-bold">EVENT LOG</h2>
      <ul className="space-y-1 font-mono text-[10.5px] leading-snug">
        {events.map((e,i)=><li key={e.tick+'-'+i} className="border-l-2 border-[#0e7c9c] pl-2">{e.text}</li>)}
      </ul>
    </section>
  </div>
}
