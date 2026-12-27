import { useSimStore } from '../../store/useSimStore'

const L = [
  { id: 'VIS_L', y: 24 }, { id: 'VIS_R', y: 56 }, { id: 'LOOM', y: 88 },
  { id: 'ORN_L', y: 120 }, { id: 'ORN_R', y: 152 },
]
const M = [
  { id: 'LC4', y: 32 }, { id: 'GF', y: 64 }, { id: 'MBON', y: 104 }, { id: 'INH', y: 144 },
]
const R = [
  { id: 'TURN_L', y: 24 }, { id: 'TURN_R', y: 56 }, { id: 'PITCH', y: 88 },
  { id: 'THRUST', y: 120 }, { id: 'ESCAPE', y: 152 },
]
// [fromIdx, toIdx, valueIdx, sign] — valueIdx indexes sensoryVals / motorVals
const edges: [number, number, number, 'e' | 'i'][] = [
  [0, 0, 0, 'e'], [1, 0, 1, 'e'], [2, 1, 2, 'e'], [3, 2, 3, 'e'], [4, 2, 4, 'e'],
  [0, 3, 0, 'i'], [1, 3, 1, 'i'],
]
const edges2: [number, number, number, 'e' | 'i'][] = [
  [0, 1, 0, 'e'], [0, 0, 1, 'e'], [1, 4, 2, 'e'], [1, 3, 3, 'e'],
  [2, 0, 0, 'e'], [2, 1, 1, 'e'], [3, 0, 0, 'i'], [3, 1, 1, 'i'],
]

export function Bar({ label, v, color = '#0e7c9c' }: { label: string; v: number; color?: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, v)) * 100)
  return (
    <div className="flex items-center gap-2">
      <span className="w-[74px] shrink-0">{label}</span>
      <span className="h-2.5 flex-1 border border-[#17211c] bg-white">
        <span className="block h-full" style={{ width: `${pct}%`, background: color }} />
      </span>
      <span className="w-9 text-right">{v.toFixed(2)}</span>
    </div>
  )
}

export default function ConnectomeMiniGraph() {
  const s = useSimStore(x => x.sensory), m = useSimStore(x => x.motor)
  const sensoryVals = [s.vision_left, s.vision_right, s.looming, s.odor_left, s.odor_right]
  const motorVals = [m.left_turn, m.right_turn, Math.abs(m.pitch), m.thrust, m.escape]
  const node = (x: number, y: number, label: string, v: number, color: string) => (
    <g key={label}>
      <circle cx={x} cy={y} r={10.5} fill="#fff" stroke="#17211c" strokeWidth={1} />
      <circle cx={x} cy={y} r={3.5 + Math.min(1, v) * 5.5} fill={color} opacity={0.25 + Math.min(1, v) * 0.75} />
      <text x={x} y={y + 21} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#17211c">{label}</text>
    </g>
  )
  return (
    <div>
      <svg viewBox="0 0 264 182" className="w-full" role="img"
        aria-label="Connectome activity: sensory to interneuron to motor">
        <text x={34} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">SENSORY</text>
        <text x={132} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">RELAY</text>
        <text x={230} y={11} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">MOTOR</text>
        {edges.map(([a, b, w, sign], i) => (
          <line key={'a' + i} x1={45} y1={L[a].y} x2={121} y2={M[b].y}
            stroke={sign === 'e' ? '#0e7c9c' : '#d9534a'}
            strokeWidth={1 + sensoryVals[w] * 2.5} opacity={0.12 + sensoryVals[w] * 0.85} />
        ))}
        {edges2.map(([a, b, w, sign], i) => (
          <line key={'b' + i} x1={143} y1={M[a].y} x2={219} y2={R[b].y}
            stroke={sign === 'e' ? '#0e7c9c' : '#d9534a'}
            strokeWidth={1 + motorVals[w] * 2.5} opacity={0.12 + motorVals[w] * 0.85} />
        ))}
        {L.map((n, i) => node(34, n.y, n.id, sensoryVals[i], '#0e7c9c'))}
        {M.map((n, i) => node(132, n.y, n.id, Math.max(sensoryVals[i % 5], motorVals[i] * 0.7), i === 3 ? '#d9534a' : '#2e7d5b'))}
        {R.map((n, i) => node(230, n.y, n.id, motorVals[i], '#b96a1e'))}
      </svg>
      <div className="mt-1 space-y-1 font-mono text-[11px]">
        <Bar label="L_TURN" v={m.left_turn} />
        <Bar label="R_TURN" v={m.right_turn} />
        <Bar label="THRUST" v={m.thrust} color="#2e7d5b" />
        <Bar label="ESCAPE" v={m.escape} color="#c63b32" />
      </div>
      <p className="mt-2 font-mono text-[10px] text-[#5a6a5f]">
        <span className="text-[#0e7c9c]">— excitatory</span>{'  '}
        <span className="text-[#d9534a]">— inhibitory</span>
      </p>
    </div>
  )
}
