import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { simRef } from '../../store/useSimStore'
import { terrainHeight } from '../../sim/engine'

/** Procedural articulated Drosophila (GLB slot: replace group contents, keep refs/animation). */
export default function FlyModel(){
  const root=useRef<THREE.Group>(null!), body=useRef<THREE.Group>(null!)
  const wingL=useRef<THREE.Group>(null!), wingR=useRef<THREE.Group>(null!)
  const legs=useRef<(THREE.Group|null)[]>([])
  const ring=useRef<THREE.Mesh>(null!)
  const shadow=useRef<THREE.Mesh>(null!)
  const wingGeo=useMemo(()=>{
    const s=new THREE.Shape(); s.moveTo(0,0); s.quadraticCurveTo(0.5,0.2,0.78,0.03); s.quadraticCurveTo(0.48,-0.17,0,0)
    return new THREE.ShapeGeometry(s,12)
  },[])
  const vis=useRef({pos:new THREE.Vector3(0,1.6,6),heading:0.3,pitch:0,roll:0,init:false})
  useFrame(({clock},rawDt)=>{
    const t=clock.elapsedTime
    const st=simRef.sim
    const dt=Math.min(rawDt,1/30)
    const v=vis.current
    if(!v.init){v.pos.set(...st.pos);v.heading=st.heading;v.init=true}
    // teleport/reset guard: snap only on a genuine jump, damp otherwise
    if(v.pos.distanceTo(new THREE.Vector3(...st.pos))>4) v.pos.set(...st.pos)
    else v.pos.lerp(new THREE.Vector3(...st.pos),1-Math.exp(-14*dt))
    let dh=st.heading-v.heading; dh=Math.atan2(Math.sin(dh),Math.cos(dh))
    v.heading+=dh*(1-Math.exp(-10*dt))
    v.pitch+=(st.pitch-v.pitch)*(1-Math.exp(-8*dt))
    v.roll+=(st.roll-v.roll)*(1-Math.exp(-8*dt))
    root.current.position.copy(v.pos)
    root.current.rotation.y=v.heading
    const speed=Math.hypot(st.vel[0],st.vel[2])
    body.current.rotation.set(v.pitch,0,v.roll)
    body.current.position.y=Math.sin(t*9)*0.006
    const flap=st.landed?Math.sin(t*3)*0.06:Math.sin(t*(55+st.wing_speed*45))*(0.55+st.wing_speed*0.35)
    wingL.current.rotation.z=0.25+flap; wingR.current.rotation.z=-0.25-flap
    legs.current.forEach((l,i)=>{ if(l) l.rotation.x=Math.sin(t*7+i*1.7)*0.12*(1-speed*0.3) })
    // ground locator ring + contact shadow: altitude/touchdown anchor.
    // Shadow tightens and darkens as the fly descends; ring pulses landed.
    const groundY=(terrainHeight(st.pos[0],st.pos[2])+0.04-st.pos[1])/0.62
    if(ring.current){
      ring.current.position.y=groundY
      const pulse=st.landed?1+Math.sin(t*4)*0.12:1
      ring.current.scale.setScalar(pulse)
    }
    if(shadow.current){
      shadow.current.position.y=groundY-0.012
      const alt=Math.max(0,st.pos[1]-terrainHeight(st.pos[0],st.pos[2]))
      const k=Math.min(1,alt/3.2)
      shadow.current.scale.setScalar(1.5-k*0.85)
      ;(shadow.current.material as THREE.MeshBasicMaterial).opacity=0.42-k*0.3
    }
  })
  const legPos:[number,number,number][]=[[-0.14,-0.1,-0.18],[0.14,-0.1,-0.18],[-0.17,-0.1,0],[0.17,-0.1,0],[-0.14,-0.1,0.2],[0.14,-0.1,0.2]]
  return <group ref={root} scale={0.62}>
    <mesh ref={shadow} rotation={[-Math.PI/2,0,0]} renderOrder={2}>
      <circleGeometry args={[0.5,28]}/>
      <meshBasicMaterial color="#0a1408" transparent opacity={0.4} depthWrite={false}/>
    </mesh>
    <mesh ref={ring} rotation={[-Math.PI/2,0,0]} renderOrder={999}>
      <ringGeometry args={[0.55,0.68,40]}/>
      <meshBasicMaterial color="#35c4dc" transparent opacity={0.55} depthTest={false}/>
    </mesh>
    <group ref={body}>
      {/* head + compound eyes */}
      <mesh position={[0,0.03,-0.42]} castShadow><sphereGeometry args={[0.17,24,18]}/><meshStandardMaterial color="#6b4a2f" roughness={0.65}/></mesh>
      {[-1,1].map(s=><mesh key={s} position={[s*0.11,0.07,-0.5]} scale={[0.75,1,0.9]} castShadow>
        <sphereGeometry args={[0.12,20,16]}/><meshStandardMaterial color="#a32436" roughness={0.3}/></mesh>)}
      {/* antennae */}
      {[-1,1].map(s=><mesh key={'a'+s} position={[s*0.06,0.16,-0.56]} rotation={[0.9,0,s*0.4]}>
        <cylinderGeometry args={[0.008,0.012,0.2,6]}/><meshStandardMaterial color="#2b2118"/></mesh>)}
      {/* thorax */}
      <mesh position={[0,0,-0.12]} scale={[0.9,0.95,1.25]} castShadow><sphereGeometry args={[0.21,28,20]}/><meshStandardMaterial color="#7a5a36" roughness={0.8}/></mesh>
      {/* segmented abdomen */}
      {[0,1,2,3].map(i=><mesh key={i} position={[0,-0.01+i*0.008,0.14+i*0.13]} scale={[1-i*0.13,0.92-i*0.1,1]} castShadow>
        <sphereGeometry args={[0.185,24,18]}/><meshStandardMaterial color={i%2?'#8a6a42':'#77572f'} roughness={0.75}/></mesh>)}
      {/* veined translucent wings */}
      <group ref={wingL} position={[-0.08,0.16,-0.12]} rotation={[0,0.5,0]}>
        <mesh geometry={wingGeo} rotation={[-Math.PI/2,0,Math.PI]}><meshStandardMaterial color="#d9eef2" transparent opacity={0.6} side={THREE.DoubleSide} roughness={0.15}/></mesh>
        {[0.18,0.36,0.54].map(x=><mesh key={x} position={[-x,0.002,0]} rotation={[0,0.25,0]}><boxGeometry args={[0.012,0.004,0.2]}/><meshBasicMaterial color="#7d99a3" transparent opacity={0.7}/></mesh>)}
      </group>
      <group ref={wingR} position={[0.08,0.16,-0.12]} rotation={[0,-0.5,0]}>
        <mesh geometry={wingGeo} rotation={[-Math.PI/2,0,0]}><meshStandardMaterial color="#d9eef2" transparent opacity={0.6} side={THREE.DoubleSide} roughness={0.15}/></mesh>
        {[0.18,0.36,0.54].map(x=><mesh key={x} position={[x,0.002,0]} rotation={[0,-0.25,0]}><boxGeometry args={[0.012,0.004,0.2]}/><meshBasicMaterial color="#7d99a3" transparent opacity={0.7}/></mesh>)}
      </group>
      {/* 6 legs */}
      {legPos.map((p,i)=><group key={i} ref={el=>{legs.current[i]=el}} position={p}>
        <mesh position={[p[0]>0?0.1:-0.1,-0.07,0]} rotation={[0,0,p[0]>0?-0.9:0.9]}><cylinderGeometry args={[0.009,0.012,0.24,6]}/><meshStandardMaterial color="#33261a"/></mesh>
        <mesh position={[p[0]>0?0.19:-0.19,-0.18,0.03]} rotation={[0.3,0,p[0]>0?0.25:-0.25]}><cylinderGeometry args={[0.006,0.008,0.21,6]}/><meshStandardMaterial color="#33261a"/></mesh>
      </group>)}
    </group>
  </group>
}
