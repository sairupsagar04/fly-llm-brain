import { useSimStore } from '../../store/useSimStore'

const L=[{id:'LC4_L',y:28},{id:'LC4_R',y:62},{id:'ORN',y:96},{id:'LPLC2',y:130}]
const M=[{id:'GF',y:36},{id:'DNp01',y:74},{id:'MBON',y:112},{id:'INH',y:146}]
const R=[{id:'DNa02',y:36},{id:'DNp02',y:74},{id:'THRUST',y:112},{id:'ESC',y:146}]
const edges:[number,number,number,'e'|'i'][]=[ // from L/M index, to, weight key index, sign
  [0,0,0,'e'],[1,0,1,'e'],[3,1,2,'e'],[2,2,3,'e'],[0,3,0,'i'],[1,3,1,'i'],
]
const edges2:[number,number,number,'e'|'i'][]=[[0,3,2,'e'],[1,0,0,'e'],[1,1,1,'e'],[2,2,3,'e'],[3,0,0,'i'],[3,1,1,'i']]

export default function ConnectomeMiniGraph(){
  const s=useSimStore(x=>x.sensory), m=useSimStore(x=>x.motor)
  const vals=[s.vision_left,s.vision_right,s.looming,s.odor]
  const motorVals=[m.left_turn,m.right_turn,m.thrust,m.escape]
  const node=(x:number,y:number,label:string,v:number,color:string)=>(
    <g key={label}><circle cx={x} cy={y} r={11} fill="#fff" stroke="#17211c" strokeWidth={1}/>
      <circle cx={x} cy={y} r={4+Math.min(1,v)*6} fill={color} opacity={0.25+Math.min(1,v)*0.75}/>
      <text x={x} y={y+24} textAnchor="middle" fontSize={8.5} fontFamily="ui-monospace,monospace" fill="#17211c">{label}</text></g>)
  return <div>
    <svg viewBox="0 0 264 176" className="w-full" role="img" aria-label="Connectome activity: sensory to interneuron to motor">
      <text x={34} y={12} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">SENSORY</text>
      <text x={132} y={12} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">RELAY</text>
      <text x={230} y={12} textAnchor="middle" fontSize={8} fontFamily="ui-monospace,monospace" fill="#5a6a5f">MOTOR</text>
      {edges.map(([a,b,w,sign],i)=><line key={'a'+i} x1={45} y1={L[a].y} x2={121} y2={M[b].y}
        stroke={sign==='e'?'#0e7c9c':'#d9534a'} strokeWidth={1+vals[w]*2.5} opacity={0.12+vals[w]*0.85}/>)}
      {edges2.map(([a,b,w,sign],i)=><line key={'b'+i} x1={143} y1={M[a].y} x2={219} y2={R[b].y}
        stroke={sign==='e'?'#0e7c9c':'#d9534a'} strokeWidth={1+vals[w]*2.5} opacity={0.12+vals[w]*0.85}/>)}
      {L.map((n,i)=>node(34,n.y,n.id,vals[i],'#0e7c9c'))}
      {M.map((n,i)=>node(132,n.y,n.id,Math.max(vals[i%4],motorVals[i]*0.7),i===3?'#d9534a':'#2e7d5b'))}
      {R.map((n,i)=>node(230,n.y,n.id,motorVals[i],'#b96a1e'))}
    </svg>
    <div className="mt-1 space-y-1 font-mono text-[11px]">
      {([['L_TURN',m.left_turn],['R_TURN',m.right_turn],['THRUST',m.thrust],['ESCAPE_JUMP',m.escape]] as const).map(([k,v])=>(
        <div key={k} className="flex items-center gap-2"><span className="w-24 shrink-0">{k}</span>
          <span className="h-2.5 flex-1 border border-[#17211c] bg-white"><span className="block h-full bg-[#0e7c9c]" style={{width:`${Math.round(v*100)}%`}}/></span>
          <span className="w-9 text-right">{v.toFixed(2)}</span></div>))}
    </div>
    <p className="mt-2 font-mono text-[10px] text-[#5a6a5f]"><span className="text-[#0e7c9c]">— excitatory</span>{'  '}<span className="text-[#d9534a]">— inhibitory</span></p>
  </div>
}
