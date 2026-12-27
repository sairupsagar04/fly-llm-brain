import { useSimStore, type PathwayNode } from '../../store/useSimStore'

export function Bar({ label, v, color = '#0e7c9c' }: { label: string; v: number; color?: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, v)) * 100)
  return (
    <div className="flex items-center gap-2">
      <span className="w-[52px] shrink-0">{label}</span>
      <span className="h-2.5 flex-1 border border-[#17211c] bg-white">
        <span className="block h-full" style={{ width: `${pct}%`, background: color, transition: 'width 180ms linear' }} />
      </span>
      <span className="w-8 text-right">{v.toFixed(2)}</span>
    </div>
  )
}

const COL_X = { sensory: 34, interneuron: 132, motor: 230 } as const
const shortLabel = (n: PathwayNode) =>
  (n.label || n.id).replace('vision_', 'vis_').replace('odor_', 'odor_')
    .replace('escape_jump', 'ESCAPE').replace('proboscis_extend', 'PROB')
    .slice(0, 10).toUpperCase()

/**
 * Data-driven connectome diagram: nodes/edges are the backend's real
 * top contributing pathways (w * a_pre, with synaptic sign). When no
 * backend pathways exist (browser fallback), it says so instead of
 * drawing a hard-coded fake graph.
 */
export default function ConnectomeMiniGraph() {
  const m = useSimStore(x => x.motor)
  const pathways = useSimStore(x => x.pathways)
  const connection = useSimStore(x => x.connection)

  const bars = (
    <div className="mt-1 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-[10.5px]">
      <Bar label="L_TURN" v={m.left_turn} />
      <Bar label="R_TURN" v={m.right_turn} />
      <Bar label="THRUST" v={m.thrust} color="#2e7d5b" />
      <Bar label="ESCAPE" v={m.escape} color="#c63b32" />
    </div>
  )

  if (!pathways || (connection !== 'connected' && connection !== 'connectome-only')) {
    return (
      <div>
        <p className="border border-dashed border-[#b96a1e] bg-white px-2 py-1.5 font-mono text-[10px] leading-snug text-[#7a4a1e]">
          No connectome pathways — browser fallback is steering
          (MLP/reflex). Start the backend for the real graph.
        </p>
        {bars}
      </div>
    )
  }

  const byRole = { sensory: [] as PathwayNode[], interneuron: [] as PathwayNode[], motor: [] as PathwayNode[] }
  for (const n of pathways.nodes) {
    const role = (n.role in byRole ? n.role : 'interneuron') as keyof typeof byRole
    if (byRole[role].length < 6) byRole[role].push(n)
  }
  const pos = new Map<string, { x: number; y: number; node: PathwayNode }>()
  for (const role of Object.keys(byRole) as (keyof typeof byRole)[]) {
    const list = byRole[role]
    list.forEach((node, i) => {
      pos.set(node.id, {
        x: COL_X[role],
        y: list.length === 1 ? 88 : 24 + (i * 128) / Math.max(1, list.length - 1),
        node,
      })
    })
  }
  const maxContrib = Math.max(0.001, ...pathways.edges.map(e => Math.abs(e.contribution)))
  return (
    <div>
      <svg viewBox="0 0 264 182" className="h-[142px] w-full" role="img"
        aria-label="Live connectome top pathways: sensory to interneuron to motor">
        <text x={34} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">SENSORY</text>
        <text x={132} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">RELAY</text>
        <text x={230} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">MOTOR</text>
        {pathways.edges.map((e, i) => {
          const a = pos.get(e.pre), b = pos.get(e.post)
          if (!a || !b) return null
          const strength = Math.abs(e.contribution) / maxContrib
          return (
            <line key={i} x1={a.x + 11} y1={a.y} x2={b.x - 11} y2={b.y}
              stroke={e.sign >= 0 ? '#0e7c9c' : '#d9534a'}
              strokeWidth={0.7 + strength * 3} opacity={0.15 + strength * 0.85}>
              <title>{`${e.pre} → ${e.post} w=${e.weight} ${e.transmitter || ''} contrib=${e.contribution}`}</title>
            </line>
          )
        })}
        {[...pos.values()].map(({ x, y, node }) => {
          const v = Math.min(1, Math.abs(node.activation))
          const color = node.activation < 0 ? '#d9534a'
            : node.role === 'motor' ? '#b96a1e' : '#0e7c9c'
          return (
            <g key={node.id}>
              <circle cx={x} cy={y} r={10.5} fill="#fff" stroke="#17211c" strokeWidth={1} />
              <circle cx={x} cy={y} r={3.5 + v * 5.5} fill={color} opacity={0.25 + v * 0.75} />
              <text x={x} y={y + 21} textAnchor="middle" fontSize={7.5}
                fontFamily="ui-monospace,monospace" fill="#17211c">
                {shortLabel(node)}
              </text>
              <title>{`${node.id} (${node.role}) activation=${node.activation}`}</title>
            </g>
          )
        })}
      </svg>
      <p className="font-mono text-[9px] leading-snug text-[#5a6a5f]">
        top {pathways.edges.length} contributing edges (w·a) · chain{' '}
        {pathways.top_motor_chain.join(' → ') || '—'}
      </p>
      {bars}
    </div>
  )
}
