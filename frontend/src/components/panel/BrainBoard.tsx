import ConnectomeMiniGraph, { Bar } from './ConnectomeMiniGraph'
import { useSimStore } from '../../store/useSimStore'

const badge: Record<string, string> = {
  CRUISING: 'bg-[#2e7d5b] text-white', AVOIDING: 'bg-[#e8a33d] text-black',
  EVADING: 'bg-[#c63b32] text-white', FORAGING: 'bg-[#0e7c9c] text-white',
  LANDED: 'bg-[#7a4a1e] text-white',
}

function Sparkline({ history }: { history: number[] }) {
  if (history.length < 2) {
    return <p className="font-mono text-[10px] text-[#5a6a5f]">reward history appears after generation 1</p>
  }
  const w = 248, h = 44, pad = 4
  const min = Math.min(...history), max = Math.max(...history)
  const span = max - min || 1
  const pts = history.map((v, i) =>
    `${pad + (i / (history.length - 1)) * (w - pad * 2)},${h - pad - ((v - min) / span) * (h - pad * 2)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full border border-[#c9d2c6] bg-white" role="img"
      aria-label={`Best fitness per generation, latest ${history[history.length - 1].toFixed(1)}`}>
      <polyline points={pts} fill="none" stroke="#2e7d5b" strokeWidth={1.8} />
      <text x={pad} y={11} fontSize={8.5} fontFamily="ui-monospace,monospace" fill="#5a6a5f">
        best/gen {min.toFixed(1)} → {history[history.length - 1].toFixed(1)}
      </text>
    </svg>
  )
}

export default function BrainBoard() {
  const tick = useSimStore(s => s.tick), state = useSimStore(s => s.state), llm = useSimStore(s => s.llm)
  const events = useSimStore(s => s.events), connection = useSimStore(s => s.connection)
  const sensory = useSimStore(s => s.sensory), training = useSimStore(s => s.training)
  const setTraining = useSimStore(s => s.setTraining)
  const speeds = [1, 5, 20] as const
  return (
    <div className="flex h-full flex-col overflow-y-auto bg-[#f7f8f5] text-[#17211c]">
      <header className="border-b border-[#17211c] p-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h1 className="text-[15px] font-bold leading-tight tracking-tight">Fly-LLM-Brain</h1>
            <p className="font-mono text-[10px] text-[#5a6a5f]">Drosophila · outdoor meadow · connectome + LLM</p>
          </div>
          <span className={`px-2 py-1 font-mono text-[10px] font-bold ${badge[state]}`}>{state}</span>
        </div>
        <div className="mt-2 flex justify-between font-mono text-[11px]">
          <span>{connection === 'connected' ? '● Connected' : '○ Mock Mode'}</span>
          <span>tick {tick}</span>
        </div>
        {connection !== 'connected' && (
          <p className="mt-1 border border-[#b96a1e] bg-[#fdf3e3] px-2 py-1 font-mono text-[10px]">
            MOCK FEED — simulated telemetry, no backend/Ollama call.
          </p>
        )}
      </header>

      <section className="border-b border-[#c9d2c6] p-3" aria-label="Training">
        <div className="flex items-center justify-between">
          <h2 className="font-mono text-[11px] font-bold">
            {training.enabled ? `TRAINING ${training.speed}x` : 'LIVE'}
          </h2>
          <div className="flex border border-[#17211c]" role="group" aria-label="Simulation speed">
            {speeds.map(sp => (
              <button key={sp} aria-pressed={training.enabled && training.speed === sp}
                onClick={() => setTraining({ enabled: true, speed: sp })}
                className={`cursor-pointer px-2 py-1 font-mono text-[11px] font-bold focus-visible:outline-2 focus-visible:outline-[#0e7c9c] ${
                  training.enabled && training.speed === sp ? 'bg-[#17211c] text-white' : 'bg-white hover:bg-[#e9ede8]'}`}>
                {sp}x
              </button>
            ))}
            <button aria-pressed={!training.enabled}
              onClick={() => setTraining({ enabled: false })}
              className={`cursor-pointer px-2 py-1 font-mono text-[11px] font-bold focus-visible:outline-2 focus-visible:outline-[#0e7c9c] ${
                !training.enabled ? 'bg-[#17211c] text-white' : 'bg-white hover:bg-[#e9ede8]'}`}>
              Live
            </button>
          </div>
        </div>
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-[11px]">
          <span>episode <b>{training.episode}</b></span>
          <span>generation <b>{training.generation}</b></span>
          <span>reward <b>{training.reward.toFixed(1)}</b></span>
          <span>success <b>{Math.round(training.successRate * 100)}%</b></span>
          <span>best fit <b>{training.bestFitness.toFixed(1)}</b></span>
          <span>mean fit <b>{training.meanFitness.toFixed(1)}</b></span>
        </div>
        <div className="mt-2"><Sparkline history={training.history} /></div>
        <p className="mt-1 font-mono text-[9.5px] leading-snug text-[#5a6a5f]">
          Neuroevolution: MLP policy (8→10→4) over sensory→motor, population 12
          evaluated headlessly each episode; reflexes override. Rewards +1/s
          closing, +10 land, −5 collision, −0.1 circling.
        </p>
      </section>

      <section className="border-b border-[#c9d2c6] p-3">
        <h2 className="mb-1 font-mono text-[11px] font-bold">CONNECTOME ACTIVITY</h2>
        <ConnectomeMiniGraph />
      </section>

      <section className="border-b border-[#c9d2c6] p-3" aria-label="Sensors">
        <h2 className="mb-1 font-mono text-[11px] font-bold">SENSORS</h2>
        <div className="space-y-1 font-mono text-[11px]">
          <Bar label="PROX L" v={sensory.vision_left} color="#365a6e" />
          <Bar label="PROX C" v={sensory.vision_center} color="#365a6e" />
          <Bar label="PROX R" v={sensory.vision_right} color="#365a6e" />
          <Bar label="ODOR L" v={sensory.odor_left} color="#b96a1e" />
          <Bar label="ODOR R" v={sensory.odor_right} color="#b96a1e" />
          <Bar label="LOOMING" v={sensory.looming} color="#c63b32" />
        </div>
        <p className="mt-1 font-mono text-[9.5px] text-[#5a6a5f]">
          7 compound-eye rays · bilateral antennae, wind-drifted plume
        </p>
      </section>

      <section className="border-b border-[#c9d2c6] p-3">
        <h2 className="mb-1 font-mono text-[11px] font-bold">
          LLM REASONING {connection === 'connected' ? '(qwen2.5-coder:3b)' : '(mock translator)'}
        </h2>
        <p className="text-[12px] leading-snug">
          <span className="font-mono text-[10px] text-[#5a6a5f]">PROMPT </span>{llm.prompt_summary}
        </p>
        <pre className="mt-2 overflow-x-auto border border-[#17211c] bg-[#17211c] p-2 font-mono text-[10.5px] leading-relaxed text-[#cfe8d8]">
          {JSON.stringify({ sensory_injection: llm.sensory_injection, active_neurons: llm.active_neurons, latency_ms: llm.latency_ms }, null, 1)}
        </pre>
        <p className="mt-2 text-[12px] leading-snug">{llm.interpreted_intent}</p>
        <p className="mt-1 text-[11px] leading-snug text-[#415047]">{llm.reasoning}</p>
      </section>

      <section className="p-3">
        <h2 className="mb-1 font-mono text-[11px] font-bold">EVENT LOG</h2>
        <ul className="space-y-1 font-mono text-[10.5px] leading-snug">
          {events.map((e, i) => (
            <li key={e.tick + '-' + i} className="border-l-2 border-[#0e7c9c] pl-2">{e.text}</li>
          ))}
        </ul>
      </section>
    </div>
  )
}
