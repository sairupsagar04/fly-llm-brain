import ConnectomeMiniGraph, { Bar } from './ConnectomeMiniGraph'
import { useState } from 'react'
import { backendRef, useSimStore } from '../../store/useSimStore'

const badge: Record<string, string> = {
  CRUISING: 'bg-[#2e7d5b] text-white', AVOIDING: 'bg-[#e8a33d] text-black',
  EVADING: 'bg-[#c63b32] text-white', FORAGING: 'bg-[#0e7c9c] text-white',
  LANDED: 'bg-[#7a4a1e] text-white',
}

function Sparkline({ history }: { history: number[] }) {
  if (history.length < 2) {
    return <p className="font-mono text-[10px] text-[#5a6a5f]">reward history appears after generation 1</p>
  }
  const w = 248, h = 34, pad = 4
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
  const health = useSimStore(s => s.health)
  const controlMode = useSimStore(s => s.controlMode)
  const [scenario, setScenario] = useState('')
  const live = connection === 'connected' || connection === 'connectome-only'
  const connLabel = connection === 'connected' ? '● Connected (backend + LLM)'
    : connection === 'connectome-only' ? '● Connectome-only (LLM offline)'
    : connection === 'connecting' ? '○ Connecting…' : '○ Browser fallback'
  const speeds = [1, 5, 20] as const
  return (
    <div className="flex h-full flex-col overflow-y-auto bg-[#f7f8f5] text-[#17211c]">
      <header className="border-b border-[#17211c] px-3 py-2">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h1 className="text-[15px] font-bold leading-tight tracking-tight">Fly-LLM-Brain</h1>
            <p className="font-mono text-[10px] text-[#5a6a5f]">Drosophila · meadow · connectome + LLM</p>
          </div>
          <span className={`px-2 py-1 font-mono text-[10px] font-bold ${badge[state]}`}>{state}</span>
        </div>
        <div className="mt-2 flex justify-between font-mono text-[11px]">
          <span>{connLabel}</span>
          <span>tick {tick}</span>
        </div>
        <p className="mt-1 font-mono text-[10px] text-[#5a6a5f]">
          mode <b>{controlMode}</b>
          {health?.connectome && <> · {health.connectome.neurons} neurons / {health.connectome.edges} edges
            · {health.connectome.source_label}</>}
        </p>
        {health?.connectome?.attribution && (
          <p className="mt-1 font-mono text-[9.5px] leading-snug text-[#5a6a5f]">
            Brain data: {health.connectome.attribution} ·{' '}
            {health.connectome.license} · action labels are a documented
            heuristic, dynamics are a rate-model abstraction
          </p>
        )}
        {!live && (
          <p className="mt-1 font-mono text-[10px] font-bold text-[#b96a1e]">
            BROWSER FALLBACK — connectome not steering; run
            python3 -m flybrain.server
          </p>
        )}
      </header>

      <section className="border-b border-[#c9d2c6] px-3 py-2" aria-label="Training">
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
        <div className="mt-1.5 grid grid-cols-3 gap-x-2 gap-y-0.5 font-mono text-[11px]">
          <span>ep <b>{training.episode}</b></span>
          <span>gen <b>{training.generation}</b></span>
          <span>reward <b>{training.reward.toFixed(1)}</b></span>
          <span>success <b>{Math.round(training.successRate * 100)}%</b></span>
          <span>best <b>{training.bestFitness.toFixed(1)}</b></span>
          <span>mean <b>{training.meanFitness.toFixed(1)}</b></span>
        </div>
        <div className="mt-2"><Sparkline history={training.history} /></div>
        <p className="mt-1 font-mono text-[9.5px] text-[#5a6a5f]">
          MLP 8→10→4 · pop 12 · +1/s closing, +10 land, −5 hit
        </p>
      </section>

      <section className="border-b border-[#c9d2c6] px-3 py-2">
        <h2 className="mb-0.5 font-mono text-[11px] font-bold">CONNECTOME <span className="font-normal text-[#0e7c9c]">— exc</span> <span className="font-normal text-[#d9534a]">— inh</span></h2>
        <ConnectomeMiniGraph />
      </section>

      <section className="border-b border-[#c9d2c6] px-3 py-2" aria-label="Sensors">
        <h2 className="mb-1 font-mono text-[11px] font-bold">SENSORS</h2>
        <div className="space-y-1 font-mono text-[11px]">
          <Bar label="PROX L" v={sensory.vision_left} color="#365a6e" />
          <Bar label="PROX C" v={sensory.vision_center} color="#365a6e" />
          <Bar label="PROX R" v={sensory.vision_right} color="#365a6e" />
          <Bar label="ODOR L" v={sensory.odor_left} color="#b96a1e" />
          <Bar label="ODOR R" v={sensory.odor_right} color="#b96a1e" />
          <Bar label="LOOMING" v={sensory.looming} color="#c63b32" />
        </div>

      </section>

      <section className="border-b border-[#c9d2c6] px-3 py-2">
        <h2 className="mb-0.5 font-mono text-[11px] font-bold">
          LLM {llm.status === 'ok' ? `(${health?.ollama.model ?? 'ollama'})` : ''}
        </h2>
        {llm.status === 'offline' ? (
          <p className="border border-dashed border-[#b96a1e] bg-white px-2 py-1.5 font-mono text-[10.5px] font-bold text-[#7a4a1e]">
            LLM offline — connectome running directly
          </p>
        ) : llm.status === 'pending' ? (
          <p className="font-mono text-[11px]">LLM thinking (async, sim continues)…</p>
        ) : llm.status === 'ok' ? (
          <>
            <p className="text-[12px] leading-snug">
              <span className="font-mono text-[10px] text-[#5a6a5f]">PROMPT </span>{llm.prompt_summary}
            </p>
            <div className="mt-1.5 flex flex-wrap gap-1 font-mono text-[10.5px]">
              {Object.entries(llm.sensory_injection).map(([k, v]) => (
                <span key={k} className="border border-[#c9d2c6] bg-white px-1.5 py-0.5">
                  {k} <b>{Number(v).toFixed(2)}</b>
                </span>
              ))}
              {llm.active_neurons.length > 0 && (
                <span className="border border-[#17211c] bg-[#17211c] px-1.5 py-0.5 text-white">
                  {llm.active_neurons.join(' · ')}
                </span>
              )}
            </div>
            <p className="mt-1.5 text-[12px] font-medium leading-snug">{llm.interpreted_intent}</p>
            <p className="mt-1 font-mono text-[10px] text-[#5a6a5f]">
              latency {llm.latency_ms}ms · {llm.provenance}
            </p>
          </>
        ) : (
          <p className="font-mono text-[11px] text-[#5a6a5f]">
            LLM idle — event-driven only (scenario / Explain / major transition), never in the tick loop.
          </p>
        )}
        <div className="mt-2 flex gap-1">
          <input value={scenario} onChange={e => setScenario(e.target.value)}
            placeholder="Scenario for LLM…"
            aria-label="Scenario for LLM"
            className="min-w-0 flex-1 border border-[#17211c] bg-white px-2 py-1 font-mono text-[11px]" />
          <button disabled={!live}
            onClick={() => backendRef.send?.({ type: 'run_scenario', scenario })}
            className="shrink-0 cursor-pointer border border-[#17211c] bg-[#17211c] px-2 py-1 font-mono text-[11px] font-bold text-white disabled:opacity-40">
            Run
          </button>
          <button disabled={!live}
            onClick={() => backendRef.send?.({ type: 'explain' })}
            className="shrink-0 cursor-pointer border border-[#17211c] bg-white px-2 py-1 font-mono text-[11px] font-bold disabled:opacity-40">
            Explain state
          </button>
        </div>
      </section>

      <section className="px-3 py-2">
        <h2 className="mb-1 font-mono text-[11px] font-bold">EVENT LOG</h2>
        <ul className="space-y-0.5 font-mono text-[10.5px] leading-snug">
          {events.map((e, i) => (
            <li key={e.tick + '-' + i} className="border-l-2 border-[#0e7c9c] pl-2">{e.text}</li>
          ))}
        </ul>
      </section>
    </div>
  )
}
