import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import {
  companionPoseRef, useSimStore, visualPoseRef,
} from '../../store/useSimStore'
import { quatFromPose } from '../../sim/poseBuffer'
import { mulberry32, terrainHeight } from '../../sim/engine'
import { wingBlurAmount } from '../../sim/wingBlur'
import {
  ABDOMEN_SEGMENTS, LEGS, WING_OUTLINE,
  bankFromTurnRate, escapeFlashStep, haltereAngle, legTuck, wingKinematics,
} from '../../sim/flyMorphology'
import { abdomenTexture, eyeTextures, wingTexture } from './proceduralTextures'

/**
 * Procedural articulated Drosophila (Phase 4, no Blender/GLB):
 * faceted compound eyes (hex ommatidia albedo+normal), ocelli,
 * antennae+arista, proboscis, bristled thorax, banded segmented
 * abdomen, halteres antiphase to wings, veined translucent wings
 * (flap from thrust/wing_speed, blur sector at speed), 6 jointed
 * legs with tripod gait / flight tuck, bank from turn rate, escape
 * flash from motor.escape. Shared geometry/materials; ~28 draw calls.
 */
const reducedMotion = typeof window !== 'undefined' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

function segmentBetween(
  a: THREE.Vector3, b: THREE.Vector3, r0: number, r1: number,
  geoCache: Map<string, THREE.CylinderGeometry>,
) {
  const dir = new THREE.Vector3().subVectors(b, a)
  const len = dir.length()
  const key = `${r0}|${r1}|${len.toFixed(3)}`
  let geo = geoCache.get(key)
  if (!geo) { geo = new THREE.CylinderGeometry(r1, r0, len, 6); geoCache.set(key, geo) }
  const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5)
  const quat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0), dir.normalize())
  return { geo, position: mid, quaternion: quat }
}

export default function FlyModel(
  { companion = false }: { companion?: boolean } = {},
) {
  const root = useRef<THREE.Group>(null!), body = useRef<THREE.Group>(null!)
  const wingL = useRef<THREE.Group>(null!), wingR = useRef<THREE.Group>(null!)
  const wingMatL = useRef<THREE.MeshPhysicalMaterial>(null!)
  const wingMatR = useRef<THREE.MeshPhysicalMaterial>(null!)
  const blurMatL = useRef<THREE.MeshBasicMaterial>(null!)
  const blurMatR = useRef<THREE.MeshBasicMaterial>(null!)
  const legs = useRef<(THREE.Group | null)[]>([])
  const haltereL = useRef<THREE.Group>(null!), haltereR = useRef<THREE.Group>(null!)
  const abdomen = useRef<THREE.Group>(null!)
  const proboscis = useRef<THREE.Group>(null!)
  const proboscisLevel = useRef(0)
  const flashMat = useRef<THREE.MeshStandardMaterial>(null!)
  const ring = useRef<THREE.Mesh>(null!)
  const shadow = useRef<THREE.Mesh>(null!)
  const flash = useRef(0)
  const prevHeading = useRef(companion
    ? companionPoseRef.heading : visualPoseRef.heading)
  const bank = useRef(0)
  const bristles = useRef<THREE.InstancedMesh>(null!)

  const eye = useMemo(eyeTextures, [])
  const abdomenMap = useMemo(abdomenTexture, [])
  const wingMap = useMemo(wingTexture, [])

  const wingGeo = useMemo(() => {
    const s = new THREE.Shape()
    WING_OUTLINE.forEach(([x, y], i) => i === 0 ? s.moveTo(x, y) : s.lineTo(x, y))
    const g = new THREE.ShapeGeometry(s, 16)
    // UVs matching wingTexture(): u=span/0.82, v=(chord+0.16)/0.32
    const pos = g.attributes.position as THREE.BufferAttribute
    const uv = new Float32Array(pos.count * 2)
    for (let i = 0; i < pos.count; i++) {
      uv[i * 2] = pos.getX(i) / 0.82
      uv[i * 2 + 1] = (pos.getY(i) + 0.16) / 0.32
    }
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2))
    return g
  }, [])
  const blurGeo = useMemo(() => new THREE.CircleGeometry(0.84, 24, -0.55, 1.55), [])
  const sphereHi = useMemo(() => new THREE.SphereGeometry(1, 28, 20), [])
  const sphereLo = useMemo(() => new THREE.SphereGeometry(1, 18, 13), [])

  // Leg segment transforms (static rest pose; gait rotates hip groups)
  const legMeshes = useMemo(() => {
    const cache = new Map<string, THREE.CylinderGeometry>()
    return LEGS.map(leg => {
      const hip = new THREE.Vector3(0, 0, 0)
      const knee = new THREE.Vector3(
        leg.side * leg.femurLen * 0.82, leg.femurLen * 0.52,
        Math.sin(leg.yaw) * leg.femurLen * 0.55)
      const ankle = new THREE.Vector3(
        knee.x + leg.side * leg.tibiaLen * 0.30, knee.y - leg.tibiaLen * 0.92,
        knee.z + Math.sin(leg.yaw) * leg.tibiaLen * 0.38)
      const toe = new THREE.Vector3(
        ankle.x + leg.side * 0.03, ankle.y - 0.035,
        ankle.z - 0.055) // tarsus points forward-down
      return {
        leg,
        femur: segmentBetween(hip, knee, 0.016, 0.011, cache),
        tibia: segmentBetween(knee, ankle, 0.010, 0.006, cache),
        tarsus: segmentBetween(ankle, toe, 0.006, 0.003, cache),
        knee, ankle,
      }
    })
  }, [])

  // Thorax/abdomen bristles (setae): one instanced draw call
  const bristleData = useMemo(() => {
    const rng = mulberry32(2027)
    const items: { p: THREE.Vector3; q: THREE.Quaternion; s: number }[] = []
    const up = new THREE.Vector3(0, 1, 0)
    const scatter = (centre: THREE.Vector3, radii: THREE.Vector3, n: number) => {
      for (let i = 0; i < n; i++) {
        const theta = rng() * Math.PI * 2
        const phi = Math.acos(1 - rng() * 0.95) // upper hemisphere bias
        const dir = new THREE.Vector3(
          Math.sin(phi) * Math.cos(theta), Math.cos(phi), Math.sin(phi) * Math.sin(theta))
        const p = new THREE.Vector3(
          centre.x + dir.x * radii.x, centre.y + dir.y * radii.y, centre.z + dir.z * radii.z)
        const q = new THREE.Quaternion().setFromUnitVectors(up, dir.clone().normalize())
        items.push({ p, q, s: 0.7 + rng() * 0.7 })
      }
    }
    scatter(new THREE.Vector3(0, 0.01, -0.12), new THREE.Vector3(0.185, 0.20, 0.26), 110)
    scatter(new THREE.Vector3(0, 0, 0.34), new THREE.Vector3(0.16, 0.15, 0.30), 70)
    return items
  }, [])
  useEffect(() => {
    const m = new THREE.Matrix4(), sc = new THREE.Vector3()
    bristleData.forEach((b, i) => {
      sc.setScalar(b.s)
      m.compose(b.p, b.q, sc)
      bristles.current.setMatrixAt(i, m)
    })
    bristles.current.instanceMatrix.needsUpdate = true
  }, [bristleData])

  useFrame(({ clock }, rawDt) => {
    const t = clock.elapsedTime
    const dt = Math.min(rawDt, 0.05)
    const v = companion ? companionPoseRef : visualPoseRef
    root.current.position.set(v.pos[0], v.pos[1], v.pos[2])
    // bank from turn rate, smoothed (pose quat already has sim roll)
    let dh = v.heading - prevHeading.current
    dh = Math.atan2(Math.sin(dh), Math.cos(dh))
    prevHeading.current = v.heading
    const turnRate = dt > 0 ? dh / dt : 0
    bank.current += (bankFromTurnRate(turnRate) - bank.current) * (1 - Math.exp(-6 * dt))
    const quat = companion
      ? quatFromPose(v.heading, v.pitch, v.roll)
      : visualPoseRef.quat
    body.current.quaternion.set(quat[0], quat[1], quat[2], quat[3])
    body.current.rotateZ(reducedMotion ? 0 : bank.current)
    const speed = Math.hypot(v.vel[0], v.vel[2])
    body.current.position.y = reducedMotion ? 0 : Math.sin(t * 9) * 0.006
    // abdomen breathing / curl with thrust
    if (abdomen.current) {
      const breathe = reducedMotion ? 1 : 1 + Math.sin(t * 6.2) * 0.012
      abdomen.current.scale.set(breathe, breathe, 1)
      abdomen.current.rotation.x = v.landed ? 0.04 : -0.05 - Math.min(0.12, speed * 0.02)
    }
    // wings from thrust state
    const blur = wingBlurAmount(v.wingSpeed, v.landed)
    const { amp, freq, restAngle } = wingKinematics(v.wingSpeed, v.landed, blur)
    const phase = t * freq
    const flap = Math.sin(phase) * amp
    const sweep = v.landed ? 0.55 : 0.12 // folded back over abdomen at rest
    wingL.current.rotation.set(0, sweep, restAngle + flap)
    wingR.current.rotation.set(0, -sweep, -restAngle - flap)
    const wingOpacity = 0.92 - blur * 0.62
    if (wingMatL.current) wingMatL.current.opacity = wingOpacity
    if (wingMatR.current) wingMatR.current.opacity = wingOpacity
    const blurOpacity = blur * (0.13 + 0.12 * Math.min(1.6, Math.max(0, v.wingSpeed)) / 1.6)
    if (blurMatL.current) blurMatL.current.opacity = blurOpacity
    if (blurMatR.current) blurMatR.current.opacity = blurOpacity
    // halteres antiphase
    const ha = haltereAngle(phase, v.wingSpeed, v.landed)
    if (haltereL.current) haltereL.current.rotation.z = 0.5 + ha
    if (haltereR.current) haltereR.current.rotation.z = -0.5 - ha
    // legs: tripod gait landed, streamlined tuck in flight
    const tuck = legTuck(v.landed, speed)
    legs.current.forEach((l, i) => {
      if (!l) return
      const leg = LEGS[i]
      const gait = v.landed && !reducedMotion ? Math.sin(t * 7 + leg.phase) * 0.16 : 0
      l.rotation.x = gait * (1 - tuck) + tuck * 0.38
      l.rotation.z = leg.side * tuck * -0.22
    })
    // proboscis extension from decoder command (modelled feeding
    // interface term; sugar extends, bitter suppresses). Smoothed
    // so it unfurls instead of snapping with 10 Hz telemetry.
    const probTarget = companion
      ? companionPoseRef.proboscisExtend
      : useSimStore.getState().proboscisExtend
    proboscisLevel.current += (probTarget - proboscisLevel.current)
      * (1 - Math.exp(-8 * dt))
    if (proboscis.current) {
      const k = proboscisLevel.current
      proboscis.current.rotation.x = 0.7 - k * 0.55
      proboscis.current.scale.set(1, 0.55 + k * 0.75, 1)
    }
    // escape flash from motor state (read via getState: no re-render)
    const escape = companion
      ? companionPoseRef.escape
      : useSimStore.getState().motor.escape
    flash.current = reducedMotion ? 0 : escapeFlashStep(flash.current, escape, dt)
    if (flashMat.current) {
      flashMat.current.emissiveIntensity = flash.current * 1.6
      flashMat.current.opacity = flash.current * 0.35
    }
    // ground locator ring + contact shadow
    const groundY = (terrainHeight(v.pos[0], v.pos[2]) + 0.04 - v.pos[1]) / 0.62
    if (ring.current) {
      ring.current.position.y = groundY
      const pulse = v.landed && !reducedMotion ? 1 + Math.sin(t * 4) * 0.12 : 1
      ring.current.scale.setScalar(pulse)
    }
    if (shadow.current) {
      shadow.current.position.y = groundY - 0.012
      const alt = Math.max(0, v.pos[1] - terrainHeight(v.pos[0], v.pos[2]))
      const k = Math.min(1, alt / 3.2)
      shadow.current.scale.setScalar(1.5 - k * 0.85)
      ;(shadow.current.material as THREE.MeshBasicMaterial).opacity = 0.42 - k * 0.3
    }
  })

  const chitin = { roughness: 0.62, metalness: 0.05 }
  return <group ref={root} scale={companion ? 0.56 : 0.62}>
    <mesh ref={shadow} rotation={[-Math.PI / 2, 0, 0]} renderOrder={2}>
      <circleGeometry args={[0.5, 28]} />
      <meshBasicMaterial color="#0a1408" transparent opacity={0.4} depthWrite={false} />
    </mesh>
    <mesh ref={ring} rotation={[-Math.PI / 2, 0, 0]} renderOrder={999}>
      <ringGeometry args={[0.55, 0.68, 40]} />
      <meshBasicMaterial color={companion ? "#f2a541" : "#35c4dc"} transparent opacity={0.55} depthTest={false} />
    </mesh>
    <group ref={body}>
      {/* escape flash shell */}
      <mesh scale={[0.34, 0.30, 0.78]} position={[0, 0.02, 0.05]} renderOrder={8}>
        <sphereGeometry args={[1, 20, 14]} />
        <meshStandardMaterial ref={flashMat} color="#ffb03a" emissive="#ff7a1a"
          emissiveIntensity={0} transparent opacity={0} depthWrite={false} />
      </mesh>
      {/* head */}
      <mesh geometry={sphereHi} position={[0, 0.03, -0.44]} scale={[0.165, 0.16, 0.15]} castShadow>
        <meshStandardMaterial color="#6b4a2f" {...chitin} />
      </mesh>
      {/* compound eyes: faceted, clearcoat */}
      {[-1, 1].map(s => <mesh key={s} geometry={sphereHi}
        position={[s * 0.105, 0.075, -0.50]} scale={[0.095, 0.125, 0.115]}
        rotation={[0.15, s * 0.35, s * -0.12]} castShadow>
        <meshPhysicalMaterial map={eye.map} normalMap={eye.normalMap}
          normalScale={new THREE.Vector2(0.9, 0.9)}
          roughness={0.28} clearcoat={0.85} clearcoatRoughness={0.25} />
      </mesh>)}
      {/* ocelli (3 simple eyes) */}
      {[[0, 0.185, -0.47], [-0.045, 0.175, -0.44], [0.045, 0.175, -0.44]].map((p, i) =>
        <mesh key={'oc' + i} geometry={sphereLo} position={p as [number, number, number]} scale={0.02}>
          <meshPhysicalMaterial color="#2a1408" roughness={0.15} clearcoat={1} />
        </mesh>)}
      {/* antennae: scape+pedicel+funiculus, feathery arista */}
      {[-1, 1].map(s => <group key={'ant' + s} position={[s * 0.045, 0.10, -0.56]}
        rotation={[0.85, 0, s * 0.35]}>
        <mesh position={[0, 0.045, 0]}>
          <cylinderGeometry args={[0.010, 0.014, 0.09, 6]} />
          <meshStandardMaterial color="#4a3520" roughness={0.7} />
        </mesh>
        <mesh geometry={sphereLo} position={[0, 0.11, 0]} scale={[0.028, 0.036, 0.028]}>
          <meshStandardMaterial color="#5d4226" roughness={0.75} />
        </mesh>
        <mesh position={[s * 0.02, 0.19, 0]} rotation={[0, 0, s * -0.5]}>
          <cylinderGeometry args={[0.0025, 0.004, 0.16, 5]} />
          <meshStandardMaterial color="#2b2118" roughness={0.8} />
        </mesh>
        {[0.13, 0.16, 0.19, 0.22].map((y, i) =>
          <mesh key={i} position={[s * (0.02 + (y - 0.11) * 0.45), y, 0]}
            rotation={[0, 0, s * -1.15]}>
            <cylinderGeometry args={[0.0012, 0.0012, 0.045, 4]} />
            <meshStandardMaterial color="#3a2c1c" roughness={0.85} />
          </mesh>)}
      </group>)}
      {/* proboscis: extension driven by proboscis_extend command */}
      <group ref={proboscis} position={[0, -0.07, -0.54]} rotation={[0.7, 0, 0]}>
        <mesh position={[0, -0.05, 0]}>
          <cylinderGeometry args={[0.020, 0.030, 0.11, 8]} />
          <meshStandardMaterial color="#7a5a36" roughness={0.7} />
        </mesh>
        <mesh geometry={sphereLo} position={[0, -0.115, 0]} scale={[0.045, 0.028, 0.045]}>
          <meshStandardMaterial color="#8a6a42" roughness={0.65} />
        </mesh>
      </group>
      {/* thorax + scutellum */}
      <mesh geometry={sphereHi} position={[0, 0.01, -0.13]} scale={[0.19, 0.205, 0.27]} castShadow>
        <meshStandardMaterial color="#7a5a36" roughness={0.78} metalness={0.04} />
      </mesh>
      <mesh geometry={sphereLo} position={[0, 0.10, 0.10]} scale={[0.13, 0.09, 0.11]} castShadow>
        <meshStandardMaterial color="#6e522e" roughness={0.8} />
      </mesh>
      {/* dorsal stripes on thorax */}
      {[-0.07, 0, 0.07].map((x, i) =>
        <mesh key={'ds' + i} position={[x, 0.195, -0.14]} rotation={[0.12, 0, 0]}>
          <boxGeometry args={[0.028, 0.012, 0.34]} />
          <meshStandardMaterial color="#4e3a20" roughness={0.85} />
        </mesh>)}
      {/* segmented banded abdomen */}
      <group ref={abdomen}>
        {ABDOMEN_SEGMENTS.map((seg, i) =>
          <mesh key={i} geometry={sphereHi}
            position={[0, seg.y, seg.z]}
            scale={[seg.radius, seg.radius * seg.squashY, seg.radius * 0.78]}
            castShadow>
            <meshStandardMaterial map={abdomenMap} roughness={0.58} metalness={0.06} />
          </mesh>)}
      </group>
      {/* bristles */}
      <instancedMesh ref={bristles} args={[undefined, undefined, bristleData.length]}
        frustumCulled={false}>
        <coneGeometry args={[0.0035, 0.055, 4]} />
        <meshStandardMaterial color="#241a10" roughness={0.9} />
      </instancedMesh>
      {/* halteres */}
      {([[-1, haltereL], [1, haltereR]] as const).map(([s, ref]) =>
        <group key={'hal' + s} ref={ref} position={[s * 0.13, 0.02, 0.06]}>
          <mesh position={[s * 0.07, 0, 0.02]} rotation={[0, 0, s * Math.PI / 2.3]}>
            <cylinderGeometry args={[0.006, 0.008, 0.15, 6]} />
            <meshStandardMaterial color="#c9b18a" roughness={0.6} />
          </mesh>
          <mesh geometry={sphereLo} position={[s * 0.145, -0.035, 0.035]} scale={0.032}>
            <meshStandardMaterial color="#e3d3ae" roughness={0.45} />
          </mesh>
        </group>)}
      {/* veined translucent wings + blur sectors */}
      <group position={[-0.07, 0.17, -0.10]}>
        <mesh geometry={blurGeo} scale={[-1, 1, 1]} renderOrder={3}>
          <meshBasicMaterial ref={blurMatL} color="#d9eef2" transparent opacity={0}
            side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <group ref={wingL}>
          <mesh geometry={wingGeo} rotation={[-Math.PI / 2, 0, Math.PI]} renderOrder={4}>
            <meshPhysicalMaterial ref={wingMatL} map={wingMap} transparent opacity={0.92}
              side={THREE.DoubleSide} roughness={0.18} metalness={0}
              clearcoat={0.6} depthWrite={false} />
          </mesh>
        </group>
      </group>
      <group position={[0.07, 0.17, -0.10]}>
        <mesh geometry={blurGeo} renderOrder={3}>
          <meshBasicMaterial ref={blurMatR} color="#d9eef2" transparent opacity={0}
            side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <group ref={wingR}>
          <mesh geometry={wingGeo} rotation={[-Math.PI / 2, 0, 0]} renderOrder={4}>
            <meshPhysicalMaterial ref={wingMatR} map={wingMap} transparent opacity={0.92}
              side={THREE.DoubleSide} roughness={0.18} metalness={0}
              clearcoat={0.6} depthWrite={false} />
          </mesh>
        </group>
      </group>
      {/* 6 jointed legs */}
      {legMeshes.map(({ leg, femur, tibia, tarsus, knee, ankle }, i) =>
        <group key={i} ref={el => { legs.current[i] = el }} position={leg.hip}>
          {[femur, tibia, tarsus].map((seg, k) =>
            <mesh key={k} geometry={seg.geo} position={seg.position}
              quaternion={seg.quaternion} castShadow>
              <meshStandardMaterial color="#33261a" roughness={0.75} />
            </mesh>)}
          <mesh geometry={sphereLo} position={knee} scale={0.017}>
            <meshStandardMaterial color="#241a10" roughness={0.8} />
          </mesh>
          <mesh geometry={sphereLo} position={ankle} scale={0.011}>
            <meshStandardMaterial color="#241a10" roughness={0.8} />
          </mesh>
        </group>)}
    </group>
  </group>
}
