import { useEffect, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Grid, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import FlyModel from './FlyModel'
import { ARENA, clamp, computeSensoryMotor, simRef, useSimStore, type TickPayload, type Vec3 } from '../../store/useSimStore'

function MockEngine(){
  const acc=useRef(0), tick=useRef(0)
  useFrame((_,rawDt)=>{
    const s=useSimStore.getState()
    if(s.paused || s.connection==='connected') return
    const dt=Math.min(rawDt,0.05); simRef.time+=dt; acc.current+=dt
    const threat = simRef.time<simRef.threatUntil ? simRef.threatPos : null
    if(!threat && s.threatActive) useSimStore.setState({threatActive:false})
    const {sensory,motor,state}=computeSensoryMotor(simRef.pos,simRef.heading,s.obstacles,threat,simRef.foodPos,s.lightOn)
    // Steering: crossed motor turns + gentle wander + food attraction + wall repulsion.
    let turn=(motor.right_turn-motor.left_turn)*2.4 + Math.sin(simRef.time*0.35)*0.12
    if(simRef.foodPos && state==='APPROACHING'){
      const want=Math.atan2(simRef.foodPos[0]-simRef.pos[0],-(simRef.foodPos[2]-simRef.pos[2]))
      let d=want-simRef.heading; while(d>Math.PI)d-=2*Math.PI; while(d<-Math.PI)d+=2*Math.PI
      turn+=d*1.4
    }
    simRef.heading+=turn*dt
    const speed=0.75+motor.thrust*1.5+motor.escape*1.6
    const vy=(motor.climb-motor.dive)*0.9 + Math.sin(simRef.time*1.7)*0.08
    simRef.vel=[Math.sin(simRef.heading)*speed,vy,-Math.cos(simRef.heading)*speed]
    simRef.pos=[simRef.pos[0]+simRef.vel[0]*dt, simRef.pos[1]+vy*dt, simRef.pos[2]+simRef.vel[2]*dt]
    // Arena bounds: clamp + steer back inside (collision avoidance at walls).
    if(Math.abs(simRef.pos[0])>ARENA.x-0.3){ simRef.pos[0]=Math.sign(simRef.pos[0])*(ARENA.x-0.3); simRef.heading+=2.2*dt*8 }
    if(Math.abs(simRef.pos[2])>ARENA.z-0.3){ simRef.pos[2]=Math.sign(simRef.pos[2])*(ARENA.z-0.3); simRef.heading+=2.2*dt*8 }
    simRef.pos[1]=Math.min(ARENA.yMax,Math.max(ARENA.yMin,simRef.pos[1]))
    // Obstacle collision push-out.
    for(const o of s.obstacles){
      const dx=simRef.pos[0]-o.pos[0], dz=simRef.pos[2]-o.pos[2]
      if(Math.abs(dx)<o.size[0]/2+0.22 && Math.abs(dz)<o.size[2]/2+0.22 && simRef.pos[1]<o.pos[1]+o.size[1]/2){
        simRef.pos[0]+=Math.sign(dx||0.1)*0.05; simRef.pos[2]+=Math.sign(dz||0.1)*0.05; simRef.heading+=1.8*dt*10
      }
    }
    simRef.wing_speed=clamp(0.55+motor.thrust*0.7)
    simRef.rot=[clamp(-vy*0.35,-0.6,0.6),simRef.heading,clamp(-turn*0.28,-0.8,0.8)]
    // Publish telemetry at 10 Hz only — never setState per frame.
    if(acc.current>=0.1){
      acc.current=0; tick.current+=1
      const side=sensory.vision_left>sensory.vision_right?'left':'right'
      const prompt=state==='ESCAPING'?`Looming threat on ${side}`:state==='EVADING'?`Obstacle ahead (${side} vision ${(Math.max(sensory.vision_left,sensory.vision_right)).toFixed(2)})`:state==='APPROACHING'?'Odor plume detected; food source nearby':'Arena nominal; cruising'
      const payload:TickPayload={tick:tick.current,fly:{pos:[...simRef.pos] as Vec3,vel:[...simRef.vel] as Vec3,rot:[...simRef.rot] as Vec3,wing_speed:simRef.wing_speed},
        sensory,motor,state,llm:{prompt_summary:prompt,
          sensory_injection:{vision_left:+sensory.vision_left.toFixed(2),vision_right:+sensory.vision_right.toFixed(2),looming:+sensory.looming.toFixed(2),odor:+sensory.odor.toFixed(2)},
          interpreted_intent:state==='CRUISING'?'Sample arena, hold cruise thrust.':state==='APPROACHING'?'Turn up-odor toward food plume.':`Escape turn away from ${side} stimulus.`,
          active_neurons:state==='ESCAPING'?['LC4','GF','DNa02']:state==='APPROACHING'?['ORN','PN','MBON']:['LC4','LPLC2','DNa02'],
          reasoning:'Mock translator: geometry → sensory weights → crossed descending motor pathways. No Ollama call in Mock Mode.',
          latency_ms:0}}
      s.setTelemetry(payload)
    }
  })
  return null
}

function CameraRig(){
  const mode=useSimStore(s=>s.cameraMode); const {camera}=useThree(); const v=useRef(new THREE.Vector3())
  useFrame((_,dt)=>{
    if(mode==='orbit') return
    const p=new THREE.Vector3(...simRef.pos)
    if(mode==='chase'){
      const back=new THREE.Vector3(-Math.sin(simRef.heading)*3.2,1.3,Math.cos(simRef.heading)*3.2)
      v.current.copy(p).add(back); camera.position.lerp(v.current,1-Math.exp(-4*dt)); camera.lookAt(p)
    }else{ // fly-eye POV
      camera.position.copy(p).add(new THREE.Vector3(Math.sin(simRef.heading)*0.45,0.12,-Math.cos(simRef.heading)*0.45))
      camera.lookAt(p.clone().add(new THREE.Vector3(Math.sin(simRef.heading)*4,simRef.rot[0]*-2,-Math.cos(simRef.heading)*4)))
    }
  })
  return mode==='orbit' ? <OrbitControls makeDefault target={[0,1.2,0]} maxDistance={14} minDistance={2}/> : null
}

function Stimuli(){
  const obstacles=useSimStore(s=>s.obstacles), hasFood=useSimStore(s=>s.hasFood)
  const threatActive=useSimStore(s=>s.threatActive), lightOn=useSimStore(s=>s.lightOn)
  const food=useRef<THREE.Mesh>(null!), threat=useRef<THREE.Mesh>(null!)
  useFrame(({clock})=>{
    const t=clock.elapsedTime
    if(food.current){ const k=1+Math.sin(t*3)*0.12; food.current.scale.set(k,k,k) }
    if(threat.current){ threat.current.position.set(...simRef.threatPos); threat.current.position.y+=Math.sin(t*10)*0.08 }
  })
  return <>
    {lightOn && <directionalLight position={[4,7,3]} intensity={2.4} castShadow shadow-mapSize={[1024,1024]}/>}
    {!lightOn && <directionalLight position={[-4,5,-3]} intensity={0.5}/>}
    {obstacles.map(o=><mesh key={o.id} position={o.pos} castShadow receiveShadow>
      <boxGeometry args={o.size}/><meshStandardMaterial color={o.kind==='wall'?'#365a6e':'#8a94a0'} roughness={0.85}/></mesh>)}
    {hasFood && simRef.foodPos && <group position={simRef.foodPos}>
      <mesh ref={food}><sphereGeometry args={[0.55,24,18]}/><meshStandardMaterial color="#e8a33d" transparent opacity={0.32}/></mesh>
      <mesh position={[0,-0.35,0]}><cylinderGeometry args={[0.28,0.34,0.18,20]}/><meshStandardMaterial color="#b96a1e"/></mesh>
    </group>}
    {threatActive && <mesh ref={threat} castShadow><sphereGeometry args={[0.5,28,20]}/><meshStandardMaterial color="#c63b32" roughness={0.5}/></mesh>}
  </>
}

export default function FlyEnvironment(){
  useEffect(()=>{ document.title='Fly-LLM-Brain — Drosophila simulator' },[])
  return <Canvas shadows dpr={[1,1.75]} camera={{position:[6.5,4.2,7.5],fov:46}} gl={{antialias:true}}>
    <color attach="background" args={['#e9ede8']}/>
    <fog attach="fog" args={['#e9ede8',14,26]}/>
    <ambientLight intensity={0.85}/><hemisphereLight args={['#ffffff','#9aa79b',0.7]}/>
    {/* floor + grid */}
    <mesh rotation={[-Math.PI/2,0,0]} receiveShadow><planeGeometry args={[ARENA.x*2,ARENA.z*2]}/><meshStandardMaterial color="#dfe5dc" roughness={0.95}/></mesh>
    <Grid position={[0,0.01,0]} args={[ARENA.x*2,ARENA.z*2]} cellSize={0.5} sectionSize={2} cellColor="#b7c2b4" sectionColor="#7f927f" fadeDistance={22}/>
    {/* arena walls (wireframe-ish edges) */}
    <mesh position={[0,1.7,0]}><boxGeometry args={[ARENA.x*2,3.4,ARENA.z*2]}/><meshBasicMaterial color="#365a6e" wireframe transparent opacity={0.22}/></mesh>
    <Stimuli/><FlyModel/><MockEngine/><CameraRig/>
  </Canvas>
}
