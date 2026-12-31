import { useSimStore } from '../../store/useSimStore'
import { Bar, Button, Notice } from '../../ui/primitives'
import { tokens } from '../../ui/tokens'
import {
  causalityGraph, pathwayGraph,
  type GraphColumn, type GraphNode, type NeuronGraph,
} from '../../sim/lab'
import { fmt } from '../../sim/causality'
import NeuronGraphGL from './NeuronGraphGL'

export { Bar }

const COL_X: Record<GraphColumn, number> = { sensory: 38, pool: 132, motor: 226 }
const COL_LABEL: Record<GraphColumn, string> = {
  sensory: 'SENSORY', pool: 'POOL / RELAY', motor: 'MOTOR',
}
const shortLabel = (n: GraphNode) =>
  n.label.replace('vision_', 'vis_').replace('escape_jump', 'ESCAPE')
    .replace('proboscis_extend', 'PROB').slice(0, 12).toUpperCase()

/**
 * Live neuron graph (SVG): sensory -> pool/relay -> motor.
 * Source, in order: backend top pathways (real neuron ids, top
 * motor chain highlighted) else the causality payload (named pools
 * with population means/counts, strongest live chain highlighted).
 * Clicking a node requests a backend inspect (type / inputs /
 * outputs / activity) and pool nodes can be silenced. When neither
 * payload exists (browser fallback) it says so — no fake graph.
 */
export default function ConnectomeMiniGraph() {
  const m = useSimStore(x => x.motor)
  const pathways = useSimStore(x => x.pathways)
  const causality = useSimStore(x => x.causality)
  const connection = useSimStore(x => x.connection)
  const selected = useSimStore(x => x.selectedNeuron)
  const inspect = useSimStore(x => x.neuronInspect)
  const inspectPending = useSimStore(x => x.inspectPending)
  const silenced = useSimStore(x => x.silencedNeurons)
  const { inspectNeuron, toggleSilenceNeuron } = useSimStore.getState()
  const live = connection === 'connected' || connection === 'connectome-only'
  const engineSource = useSimStore(x => x.engineSource)
  const workerStatus = useSimStore(x => x.workerStatus)

  const bars = (
    <div className="motor-bars">
      <Bar label="L_TURN" v={m.left_turn} />
      <Bar label="R_TURN" v={m.right_turn} />
      <Bar label="THRUST" v={m.thrust} color={tokens.meadow} />
      <Bar label="ESCAPE" v={m.escape} color={tokens.danger} />
    </div>
  )

  const graph: NeuronGraph | null = !live ? null
    : pathways && pathways.nodes.length > 0 ? pathwayGraph(pathways)
    : causality ? causalityGraph(causality)
    : null

  if (engineSource === 'worker' && workerStatus === 'ready') {
    const selW = selected
    const selSilencedW = selW ? !!silenced[selW.id] : false
    return (
      <div>
        <NeuronGraphGL />
        {selW && (
          <div className="neuron-inspect" role="status"
            aria-label={`Neuron inspect: ${selW.label}`}>
            <p className="mission-title">
              {inspect?.label ?? selW.label}
              <span className="fineprint">
                {' '}id {selW.id} · {inspect?.type || selW.column}
                {inspect?.role ? ` · ${inspect.role}` : ''}
              </span>
            </p>
            <p className="mission-metrics">
              activity {fmt(inspect?.activity ?? selW.activation)}
              {selSilencedW ? ' · SILENCED' : ''}
            </p>
            {inspect && inspect.id === selW.id && (
              <>
                <p className="fineprint">
                  inputs ({inspect.inputs.length} shown):{' '}
                  {inspect.inputs.slice(0, 8).map(l =>
                    `${l.label}${l.weight != null
                      ? ` w=${l.weight.toFixed(3)}` : ''}` +
                    `${l.transmitter ? ` ${l.transmitter}` : ''}`)
                    .join(' · ') || 'none in extract'}
                </p>
                <p className="fineprint">
                  outputs ({inspect.outputs.length} shown):{' '}
                  {inspect.outputs.slice(0, 8).map(l =>
                    `${l.label}${l.weight != null
                      ? ` w=${l.weight.toFixed(3)}` : ''}` +
                    `${l.transmitter ? ` ${l.transmitter}` : ''}`)
                    .join(' · ') || 'none in extract'}
                </p>
                {inspect.note &&
                  <p className="fineprint">{inspect.note}</p>}
              </>
            )}
            <div className="scenario-row">
              <Button variant={selSilencedW ? 'primary' : 'danger'}
                onClick={() => toggleSilenceNeuron(selW.id)}>
                {selSilencedW ? 'Unsilence neuron' : 'Silence neuron'}
              </Button>
              <Button onClick={() => inspectNeuron(selW)}>
                Re-inspect
              </Button>
            </div>
          </div>
        )}
        {bars}
      </div>
    )
  }

  if (!graph) {
    return (
      <div>
        <Notice>
          No live neuron graph — reflex fallback is steering and
          has no neuron pools, so none are faked. The browser
          worker connectome graph appears when the worker pack
          loads; the backend graph appears when it connects.
        </Notice>
        {bars}
      </div>
    )
  }

  const byCol: Record<GraphColumn, GraphNode[]> = {
    sensory: [], pool: [], motor: [],
  }
  for (const n of graph.nodes) byCol[n.column].push(n)
  const rows = Math.max(1, ...Object.values(byCol).map(l => l.length))
  const height = Math.max(120, rows * 30 + 34)
  const pos = new Map<string, { x: number; y: number; node: GraphNode }>()
  for (const col of Object.keys(byCol) as GraphColumn[]) {
    const list = byCol[col]
    list.forEach((node, i) => {
      pos.set(node.id, {
        x: COL_X[col],
        y: list.length === 1 ? height / 2 + 6
          : 30 + (i * (height - 58)) / Math.max(1, list.length - 1),
        node,
      })
    })
  }
  const maxW = Math.max(0.001, ...graph.edges.map(e => e.weight))
  const sel = selected // panel persists if node rotates out of top pathways
  const selSilenced = sel ? !!silenced[sel.id] : false

  return (
    <div>
      <svg viewBox={`0 0 264 ${height}`} className="neuron-graph" role="group"
        aria-label="Live neuron graph: sensory to pool to motor. Activate a node to inspect it.">
        {(Object.keys(COL_X) as GraphColumn[]).map(col => (
          <text key={col} x={COL_X[col]} y={11} textAnchor="middle"
            fontSize={8} fontFamily={tokens.mono} fill={tokens.muted}>
            {COL_LABEL[col]}
          </text>
        ))}
        {graph.edges.map((e, i) => {
          const a = pos.get(e.pre), b = pos.get(e.post)
          if (!a || !b) return null
          const strength = Math.min(1, e.weight / maxW)
          return (
            <line key={i} x1={a.x + 11} y1={a.y} x2={b.x - 11} y2={b.y}
              className={e.highlighted ? 'graph-edge is-highlighted' : 'graph-edge'}
              stroke={e.highlighted ? tokens.amber
                : e.sign >= 0 ? tokens.accent : tokens.coral}
              strokeWidth={e.highlighted ? 2.6 : 0.7 + strength * 2.4}
              opacity={e.highlighted ? 1 : 0.15 + strength * 0.7}>
              <title>{`${e.pre} → ${e.post}`}</title>
            </line>
          )
        })}
        {[...pos.values()].map(({ x, y, node }) => {
          const v = Math.min(1, Math.abs(node.activation ?? 0))
          const isSel = sel?.id === node.id
          const isSilenced = !!silenced[node.id]
          const color = isSilenced ? tokens.muted
            : (node.activation ?? 0) < 0 ? tokens.coral
            : node.column === 'motor' ? tokens.amber : tokens.accent
          return (
            <g key={node.id} className="graph-node" tabIndex={0} role="button"
              aria-label={`Inspect ${node.label}`}
              aria-pressed={isSel}
              onClick={() => inspectNeuron(node)}
              onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault(); inspectNeuron(node)
                }
              }}>
              <circle cx={x} cy={y} r={13} fill="transparent" />
              <circle cx={x} cy={y} r={10.5} fill={tokens.surface}
                stroke={isSel ? tokens.amber : tokens.ink}
                strokeWidth={isSel ? 2.2 : 1}
                strokeDasharray={isSilenced ? '3 2' : undefined} />
              <circle cx={x} cy={y} r={3.5 + v * 5.5} fill={color}
                opacity={0.25 + v * 0.75} />
              {isSilenced && (
                <line x1={x - 8} y1={y + 8} x2={x + 8} y2={y - 8}
                  stroke={tokens.coral} strokeWidth={1.6} />
              )}
              <text x={x} y={y + 21} textAnchor="middle" fontSize={7.5}
                fontFamily={tokens.mono}
                fill={isSel ? tokens.amber : tokens.ink}>
                {shortLabel(node)}
              </text>
              <title>
                {`${node.label} (${node.id}) ${node.column}` +
                  ` activity=${fmt(node.activation)}` +
                  (node.count != null ? ` · ${node.count} neurons` : '') +
                  (isSilenced ? ' · SILENCED' : '') + ' — click to inspect'}
              </title>
            </g>
          )
        })}
      </svg>
      <p className="graph-note">
        {graph.source === 'pathways'
          ? `top ${graph.edges.length} contributing edges (w·a)`
          : 'causality pools (population means)'} · {graph.highlightLabel}
        {' '}· click a node to inspect
      </p>
      {sel && (
        <div className="neuron-inspect" role="status"
          aria-label={`Neuron inspect: ${sel.label}`}>
          <p className="mission-title">
            {inspect?.label ?? sel.label}
            <span className="fineprint">
              {' '}id {sel.id} · {inspect?.type || sel.column}
              {inspect?.role ? ` · ${inspect.role}` : ''}
              {sel.count != null ? ` · pool of ${sel.count}` : ''}
            </span>
          </p>
          <p className="mission-metrics">
            activity {fmt(inspect?.activity ?? sel.activation)}
            {selSilenced ? ' · SILENCED' : ''}
            {inspectPending && !inspect
              ? ' · inspect requested — waiting for backend neuron_inspect…'
              : ''}
          </p>
          {inspect && inspect.id === sel.id ? (
            <>
              <p className="fineprint">
                inputs ({inspect.inputs.length}):{' '}
                {inspect.inputs.slice(0, 8).map(l =>
                  `${l.label}${l.weight != null ? ` w=${l.weight}` : ''}` +
                  `${l.transmitter ? ` ${l.transmitter}` : ''}`).join(' · ')
                  || 'none reported'}
              </p>
              <p className="fineprint">
                outputs ({inspect.outputs.length}):{' '}
                {inspect.outputs.slice(0, 8).map(l =>
                  `${l.label}${l.weight != null ? ` w=${l.weight}` : ''}` +
                  `${l.transmitter ? ` ${l.transmitter}` : ''}`).join(' · ')
                  || 'none reported'}
              </p>
              {inspect.note && <p className="fineprint">{inspect.note}</p>}
            </>
          ) : !inspectPending && (
            <p className="fineprint">
              No inspect payload yet — backend may not support
              inspect_neuron yet; local readout above is payload data only.
            </p>
          )}
          <div className="scenario-row">
            <Button variant={selSilenced ? 'primary' : 'danger'}
              disabled={!sel.silenceable}
              onClick={() => toggleSilenceNeuron(sel.id)}>
              {selSilenced ? 'Unsilence neuron' : 'Silence neuron'}
            </Button>
            <Button onClick={() => inspectNeuron(sel)}>Re-inspect</Button>
          </div>
          {!sel.silenceable && (
            <p className="fineprint">
              Sensor/motor readouts cannot be silenced — pick a pool/relay node.
            </p>
          )}
        </div>
      )}
      {bars}
    </div>
  )
}
