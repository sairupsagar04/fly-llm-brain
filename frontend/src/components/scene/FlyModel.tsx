import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { visualPoseRef } from '../../store/useSimStore'
import { terrainHeight } from '../../sim/engine'
import { wingBlurAmount } from '../../sim/wingBlur'

/** Procedural articulated Drosophila (GLB slot: replace group contents, keep refs/animation). */
const reducedMotion = typeof window !== 'undefined' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

export default function FlyModel(){
  const root=useRef<THREE.Group>(null!), body=useRef<THREE.Group>(null!)
  const wingL=useRef<THREE.Group>(null!), wingR=useRef<THREE.Group>(null!)
  const wingMatL=useRef<THREE.MeshStandardMaterial>(null!)
  const wingMatR=useRef<THREE.MeshStandardMaterial>(null!)
  const blurMatL=useRef<THREE.MeshBasicMaterial>(null!)
  const blurMatR=useRef<THREE.MeshBasicMaterial>(null!)
  const legs=useRef<(THREE.Group|null)[]>([])
  const ring=useRef<THREE.Mesh>(null!)
  const shadow=useRef<THREE.Mesh>(null!)
  const wingGeo=useMemo(()=>{
    const s=new THREE.Shape(); s.moveTo(0,0); s.quadraticCurveTo(0.5,0.2,0.78,0.03); s.quadraticCurveTo(0.48,-0.17,0,0)
    return new THREE.ShapeGeometry(s,12)
  },[])
  // Blur sector: fan in the flap plane (x outward, y up) spanning the
  // flap arc, radius = wing length. Mirrored per side via scale.x.
  const blurGeo=useMemo(()=>new THREE.CircleGeometry(0.8,20,-0.55,1.5),[])
  useFrame(({clock})=>{
    const t=clock.elapsedTime
    // Single visual pose (interpolated backend ticks, or direct 60 Hz
    // browser sim). No per-channel lerps here — that triple-lerp
    // fighting was the shake. Orientation via quaternion slerp result.
    const v=visualPoseRef
    root.current.position.set(v.pos[0],v.pos[1],v.pos[2])
    body.current.quaternion.set(v.quat[0],v.quat[1],v.quat[2],v.quat[3])
    const speed=Math.hypot(v.vel[0],v.vel[2])
    body.current.position.y=reducedMotion?0:Math.sin(t*9)*0.006
    // Wings: literal flap only while it reads as motion (<~6 Hz, i.e.
    // landed/idle). In flight, crossfade to a translucent blur sector;
    // residual flap amplitude shrinks so nothing strobes.
    const blur=wingBlurAmount(v.wingSpeed,v.landed)
    const flapAmp=(v.landed?0.06:0.55+v.wingSpeed*0.35)*(1-blur*0.92)
    const flapFreq=v.landed?3:Math.min(55+v.wingSpeed*45,2*Math.PI*7)
    const flap=Math.sin(t*flapFreq)*flapAmp
    wingL.current.rotation.z=0.25+flap; wingR.current.rotation.z=-0.25-flap
    const wingOpacity=0.6-blur*0.52
    if(wingMatL.current) wingMatL.current.opacity=wingOpacity
    if(wingMatR.current) wingMatR.current.opacity=wingOpacity
    const blurOpacity=blur*(0.13+0.12*Math.min(1.6,Math.max(0,v.wingSpeed))/1.6)
    if(blurMatL.current) blurMatL.current.opacity=blurOpacity
    if(blurMatR.current) blurMatR.current.opacity=blurOpacity
    legs.current.forEach((l,i)=>{ if(l) l.rotation.x=reducedMotion?0:Math.sin(t*7+i*1.7)*0.12*(1-speed*0.3) })
    // ground locator ring + contact shadow: altitude/touchdown anchor.
    // Shadow tightens and darkens as the fly descends; ring pulses landed.
    const groundY=(terrainHeight(v.pos[0],v.pos[2])+0.04-v.pos[1])/0.62
    if(ring.current){
      ring.current.position.y=groundY
      const pulse=v.landed&&!reducedMotion?1+Math.sin(t*4)*0.12:1
      ring.current.scale.setScalar(pulse)
    }
    if(shadow.current){
      shadow.current.position.y=groundY-0.012
      const alt=Math.max(0,v.pos[1]-terrainHeight(v.pos[0],v.pos[2]))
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
      <group position={[-0.08,0.16,-0.12]} rotation={[0,0.5,0]}>
        <mesh geometry={blurGeo} scale={[-1,1,1]} renderOrder={3}>
          <meshBasicMaterial ref={blurMatL} color="#d9eef2" transparent opacity={0} side={THREE.DoubleSide} depthWrite={false}/>
        </mesh>
        <group ref={wingL}>
        <mesh geometry={wingGeo} rotation={[-Math.PI/2,0,Math.PI]}><meshStandardMaterial ref={wingMatL} color="#d9eef2" transparent opacity={0.6} side={THREE.DoubleSide} roughness={0.15}/></mesh>
        {[0.18,0.36,0.54].map(x=><mesh key={x} position={[-x,0.002,0]} rotation={[0,0.25,0]}><boxGeometry args={[0.012,0.004,0.2]}/><meshBasicMaterial color="#7d99a3" transparent opacity={0.7}/></mesh>)}
        </group>
      </group>
      <group position={[0.08,0.16,-0.12]} rotation={[0,-0.5,0]}>
        <mesh geometry={blurGeo} renderOrder={3}>
          <meshBasicMaterial ref={blurMatR} color="#d9eef2" transparent opacity={0} side={THREE.DoubleSide} depthWrite={false}/>
        </mesh>
        <group ref={wingR}>
        <mesh geometry={wingGeo} rotation={[-Math.PI/2,0,0]}><meshStandardMaterial ref={wingMatR} color="#d9eef2" transparent opacity={0.6} side={THREE.DoubleSide} roughness={0.15}/></mesh>
        {[0.18,0.36,0.54].map(x=><mesh key={x} position={[x,0.002,0]} rotation={[0,-0.25,0]}><boxGeometry args={[0.012,0.004,0.2]}/><meshBasicMaterial color="#7d99a3" transparent opacity={0.7}/></mesh>)}
        </group>
      </group>
      {/* 6 legs */}
      {legPos.map((p,i)=><group key={i} ref={el=>{legs.current[i]=el}} position={p}>
        <mesh position={[p[0]>0?0.1:-0.1,-0.07,0]} rotation={[0,0,p[0]>0?-0.9:0.9]}><cylinderGeometry args={[0.009,0.012,0.24,6]}/><meshStandardMaterial color="#33261a"/></mesh>
        <mesh position={[p[0]>0?0.19:-0.19,-0.18,0.03]} rotation={[0.3,0,p[0]>0?0.25:-0.25]}><cylinderGeometry args={[0.006,0.008,0.21,6]}/><meshStandardMaterial color="#33261a"/></mesh>
      </group>)}
    </group>
  </group>
}
