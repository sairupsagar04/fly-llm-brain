import { create } from 'zustand'

export type Vec3 = [number, number, number]
export type FlightState = 'CRUISING'|'EVADING'|'APPROACHING'|'HOVERING'|'ESCAPING'
export type CameraMode = 'orbit'|'chase'|'pov'
export interface Obstacle { id:number; pos:Vec3; size:Vec3; kind:'box'|'pillar'|'wall' }
export interface Sensory { vision_left:number; vision_right:number; looming:number; odor:number; light:number }
export interface Motor { left_turn:number; right_turn:number; thrust:number; escape:number; climb:number; dive:number }
export interface LlmInfo { prompt_summary:string; sensory_injection:Record<string,number>; interpreted_intent:string; active_neurons:string[]; reasoning:string; latency_ms:number }
export interface TickPayload { tick:number; fly:{pos:Vec3;vel:Vec3;rot:Vec3;wing_speed:number}; sensory:Sensory; motor:Motor; state:FlightState; llm:LlmInfo }
export interface SimEvent { tick:number; text:string }

/** 60fps mutable telemetry — deliberately outside React/Zustand. useFrame reads/writes this. */
export const simRef = {
  pos:[0,1.2,0] as Vec3, vel:[0.7,0,-0.2] as Vec3, rot:[0,0.4,0] as Vec3,
  wing_speed:1, heading:0.4, threatUntil:0, threatPos:[2.5,1.6,-2.5] as Vec3,
  foodPos:null as Vec3|null, time:0,
}
export const ARENA = { x:5, yMin:0.35, yMax:3.2, z:3.4 }
const clamp=(v:number,a=0,b=1)=>Math.min(b,Math.max(a,v))
const dist=(a:Vec3,b:Vec3)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])

/** Pure mock connectome: sensory geometry -> motor commands. Unit-tested. */
export function computeSensoryMotor(pos:Vec3, heading:number, obstacles:Obstacle[], threat:Vec3|null, food:Vec3|null, lightOn:boolean){
  let vl=0, vr=0, looming=0, odor=0
  const fwd:Vec3=[Math.sin(heading),0,-Math.cos(heading)]
  const right:Vec3=[Math.cos(heading),0,Math.sin(heading)]
  for(const o of obstacles){
    const d:Vec3=[o.pos[0]-pos[0],0,o.pos[2]-pos[2]]; const dd=Math.hypot(d[0],d[2])||0.001
    const ahead=(d[0]*fwd[0]+d[2]*fwd[2])/dd; const side=(d[0]*right[0]+d[2]*right[2])/dd
    const strength=clamp((2.2-dd)/2.2)*clamp(ahead)
    if(side>0) vr=Math.max(vr,strength); else vl=Math.max(vl,strength)
  }
  if(threat){ const d=dist(pos,threat); looming=clamp((3.2-d)/3.2)
    const side=(threat[0]-pos[0])*right[0]+(threat[2]-pos[2])*right[2]
    if(side>0) vr=Math.max(vr,looming); else vl=Math.max(vl,looming) }
  if(food) odor=clamp((3.5-dist(pos,food))/3.5)
  const sensory:Sensory={vision_left:vl,vision_right:vr,looming,odor,light:lightOn?0.7:0.1}
  // Crossed descending pathways: stimulus left -> turn right (and vice versa).
  const motor:Motor={
    left_turn:clamp(vr*1.2), right_turn:clamp(vl*1.2),
    thrust:clamp(0.45+odor*0.4+looming*0.5), escape:clamp(looming*1.3),
    climb:clamp(looming*0.8+(lightOn?0.15:0)), dive:clamp(Math.max(vl,vr)*0.35),
  }
  const state:FlightState = looming>0.38?'ESCAPING':Math.max(vl,vr)>0.35?'EVADING':odor>0.35?'APPROACHING':'CRUISING'
  return {sensory,motor,state}
}

interface SimStore {
  tick:number; state:FlightState; sensory:Sensory; motor:Motor; llm:LlmInfo;
  events:SimEvent[]; obstacles:Obstacle[]; paused:boolean; cameraMode:CameraMode;
  connection:'mock'|'connected'|'connecting'; lightOn:boolean; hasFood:boolean; threatActive:boolean;
  setTelemetry:(p:TickPayload)=>void; setConnection:(c:SimStore['connection'])=>void;
  addObstacle:()=>void; removeObstacle:()=>void; triggerThreat:()=>void; dropFood:()=>void;
  togglePause:()=>void; resetFly:()=>void; setCamera:(m:CameraMode)=>void; toggleLight:()=>void;
}
let nextId=3
const initialLlm:LlmInfo={prompt_summary:'Mock arena nominal; no looming stimulus.',sensory_injection:{vision:0.1,odor:0},interpreted_intent:'Cruise and sample the arena.',active_neurons:['LC4','DNa02'],reasoning:'Mock translator only — no backend/Ollama call made.',latency_ms:0}
export const useSimStore=create<SimStore>((set)=>({
  tick:0,state:'CRUISING',
  sensory:{vision_left:0,vision_right:0,looming:0,odor:0,light:0.7},
  motor:{left_turn:0,right_turn:0,thrust:0.5,escape:0,climb:0.15,dive:0},
  llm:initialLlm,events:[{tick:0,text:'t=0 | Mock simulation started'}],
  obstacles:[{id:1,pos:[1.8,1,-1.4],size:[0.7,2,0.7],kind:'pillar'},{id:2,pos:[-2.2,0.8,1.2],size:[1.4,1.6,0.35],kind:'wall'}],
  paused:false,cameraMode:'orbit',connection:'connecting',lightOn:true,hasFood:false,threatActive:false,
  setTelemetry:(p)=>set(s=>{
    const changed=p.state!==s.state
    const events=changed?[{tick:p.tick,text:`t=${p.tick} | ${p.llm.prompt_summary} → ${p.state}`},...s.events].slice(0,8):s.events
    return {tick:p.tick,state:p.state,sensory:p.sensory,motor:p.motor,llm:p.llm,events}
  }),
  setConnection:(connection)=>set({connection}),
  addObstacle:()=>{const a=Math.random()*Math.PI*2;const o:Obstacle={id:nextId++,pos:[Math.cos(a)*2.6,1,Math.sin(a)*1.9],size:[0.65,2,0.65],kind:nextId%3===0?'wall':'box'};set(s=>({obstacles:[...s.obstacles,o]}))},
  removeObstacle:()=>set(s=>({obstacles:s.obstacles.slice(0,-1)})),
  triggerThreat:()=>{simRef.threatUntil=simRef.time+3;simRef.threatPos=[simRef.pos[0]+Math.sin(simRef.heading)*2.4,simRef.pos[1]+0.4,simRef.pos[2]-Math.cos(simRef.heading)*2.4];set({threatActive:true})},
  dropFood:()=>{simRef.foodPos=[-2.8,0.7,-2.2];set({hasFood:true})},
  togglePause:()=>set(s=>({paused:!s.paused})),
  resetFly:()=>{simRef.pos=[0,1.2,0];simRef.vel=[0.7,0,-0.2];simRef.heading=0.4;simRef.threatUntil=0;set({threatActive:false})},
  setCamera:(cameraMode)=>set({cameraMode}),
  toggleLight:()=>set(s=>({lightOn:!s.lightOn})),
}))
export { clamp }
