import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import FlyModel from './FlyModel'
import {
  currentThreatPos, isBrowserOwnedMode, placementGhostRef, poseBuffer,
  simRef, trainingRef, useSimStore, visualPoseRef,
  type TickPayload, type Vec3,
} from '../../store/useSimStore'
import { quatFromPose } from '../../sim/poseBuffer'
import { CameraBranchHysteresis, snapToShadowTexel } from '../../sim/cameraHysteresis'
import {
  RAY_OFFSETS, RAY_RANGE, castVisionRays, clearCameraPosition, createSim,
  mulberry32, stepSim, swoopThreat, terrainHeight,
  type Env, type LocalControlMode, type Obstacle,
} from '../../sim/engine'
import {
  resolvePlacementPoint, THREAT_SPAWN_HEIGHT,
} from '../../sim/placement'
import { evolveAsync, evolutionInFlight } from '../../sim/evolutionClient'
import { DPR_TIERS, initialQuality, nextQuality } from '../../sim/quality'
import { grassCountForTier } from '../../sim/flyMorphology'
import { barkTextures, groundTextures, rockTextures } from './proceduralTextures'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'

const EPISODE_SECONDS = 26

function MockEngine() {
  const acc = useRef(0), tick = useRef(0)
  useFrame((_, rawDt) => {
    const s = useSimStore.getState()
    // Browser-owned modes (reflex / evolved MLP) run the local engine
    // even when the backend is connected — standing down for a backend
    // that is not steering them was the flatline bug. Connectome modes
    // stand down only while the backend is actually driving; with no
    // backend they fall back locally (hybrid) and the board labels it.
    const backendDriving =
      (s.connection === 'connected' || s.connection === 'connectome-only') &&
      !isBrowserOwnedMode(s.controlMode)
    if (s.paused || backendDriving) return
    const localMode: LocalControlMode =
      s.controlMode === 'evolved_mlp' ? 'evolved_mlp'
      : s.controlMode === 'reflex_baseline' ? 'reflex_baseline' : 'hybrid'
    const speedMul = trainingRef.enabled ? trainingRef.speed : 1
    // fixed-step substeps; speed-up multiplies simulated time, capped for frame budget
    let simDt = Math.min(rawDt, 0.05) * speedMul
    const step = 1 / 60
    let guard = 0
    while (simDt > 0 && guard++ < 40) {
      const dt = Math.min(step, simDt)
      simDt -= dt
      const st = simRef.sim
      const threatActive = st.time < simRef.threatUntil
      if (threatActive) {
        // Predator swoop toward the target, then hold. The env senses
        // the CURRENT swoop position — the same point ThreatMesh
        // renders — so looming tracks the visible threat.
        simRef.threatFrom = swoopThreat(simRef.threatFrom, simRef.threatPos, dt)
      } else if (s.threatActive) {
        useSimStore.setState({ threatActive: false, threatPos: null })
      }
      const env: Env = {
        obstacles: s.obstacles, foods: s.foods,
        threat: threatActive ? simRef.threatFrom : null, lightOn: s.lightOn,
      }
      stepSim(st, env, simRef.genome, dt, localMode)
      simRef.episodeTime += dt
      trainingRef.reward = st.reward

      // training: episode boundary → neuroevolution in a Web Worker
      // (never synchronous in useFrame). Fly keeps flying the current
      // best genome while the generation evaluates off-thread.
      if (trainingRef.enabled && !evolutionInFlight() &&
          (simRef.episodeTime >= EPISODE_SECONDS || (st.landed && st.time >= st.feedUntil - 2.9))) {
        simRef.episodeTime = 0
        void evolveAsync(simRef.population, env, simRef.generationSeed++)
          .then(result => {
            simRef.population = result.population
            simRef.genome = result.best
            trainingRef.generation += 1
            trainingRef.episode += 1
            trainingRef.bestFitness = result.bestFitness
            trainingRef.meanFitness = result.meanFitness
            trainingRef.successRate = result.successRate
            trainingRef.history = [...trainingRef.history, result.bestFitness].slice(-40)
            simRef.sim = createSim(500 + trainingRef.episode * 13, [(Math.random() - 0.5) * 8, 1.7, 5.5])
            trainingRef.reward = 0
          })
      }
    }
    acc.current += rawDt
    if (acc.current >= 0.1) {
      acc.current = 0
      tick.current += 1
      const st = simRef.sim, sen = st.sensory
      const side = sen.vision_left > sen.vision_right ? 'left' : 'right'
      const prompt =
        st.state === 'EVADING' ? `Looming threat closing (${sen.looming.toFixed(2)})`
        : st.state === 'AVOIDING' ? `Obstacle ${side}, proximity ${Math.max(sen.vision_left, sen.vision_center, sen.vision_right).toFixed(2)}`
        : st.state === 'FORAGING' ? `Odor L ${sen.odor_left.toFixed(2)} / R ${sen.odor_right.toFixed(2)} — casting upwind`
        : st.state === 'LANDED' ? 'On food source, feeding'
        : 'Meadow nominal; cruising with saccades'
      const payload: TickPayload = {
        tick: tick.current,
        fly: { pos: [...st.pos] as Vec3, vel: [...st.vel] as Vec3, rot: [st.pitch, st.heading, st.roll], wing_speed: st.wing_speed },
        sensory: sen, motor: st.motor, state: st.state,
        llm: {
          // Honest offline: no fabricated reasoning, no fake neurons.
          status: 'offline' as const,
          prompt_summary: prompt,
          sensory_injection: {
            vision_left: +sen.vision_left.toFixed(2), vision_center: +sen.vision_center.toFixed(2),
            vision_right: +sen.vision_right.toFixed(2), looming: +sen.looming.toFixed(2),
            odor_left: +sen.odor_left.toFixed(2), odor_right: +sen.odor_right.toFixed(2),
          },
          interpreted_intent: '',
          active_neurons: [],
          reasoning: '',
          latency_ms: 0,
          provenance: 'none',
        },
        training: { ...trainingRef },
        mode: s.controlMode,
      }
      s.setTelemetry(payload, 'local')
    }
  }, -3)
  return null
}

/**
 * Computes the single visual pose once per frame, before every
 * consumer (priority -2; MockEngine steps at -3, model/camera at 0).
 * Backend driving → interpolation buffer sampled ~100 ms behind real
 * time. Browser fallback → direct sim pose (already 60 Hz, no
 * staircase to fix, no added latency). Paused → freeze the visual
 * pose exactly where it is. A >4 m jump in either path counts as a
 * snap so the camera re-anchors instead of gliding.
 */
function PoseDriver() {
  const prevPos = useRef<Vec3 | null>(null)
  useFrame(() => {
    const s = useSimStore.getState()
    if (s.paused) return
    const v = visualPoseRef
    // Browser-owned modes render the direct local pose even when the
    // backend is connected (its ticks are meta-only there).
    const backendDriving =
      (s.connection === 'connected' || s.connection === 'connectome-only') &&
      !isBrowserOwnedMode(s.controlMode) &&
      poseBuffer.depth > 0
    if (backendDriving) {
      const pose = poseBuffer.sampleAt(performance.now())
      if (pose) {
        v.pos = pose.pos; v.vel = pose.vel
        v.heading = pose.heading; v.pitch = pose.pitch; v.roll = pose.roll
        v.quat = pose.quat; v.wingSpeed = pose.wingSpeed
        v.mode = pose.mode
        // Truthful age of the newest tick (adaptive delay makes the
        // old hardcoded +100 wrong in both directions).
        v.tickAgeMs = Math.max(0, pose.newestAgeMs)
      }
      v.bufferDepth = poseBuffer.depth
      // Store seq, not buffer high-water mark: after reset the
      // buffer retains pre-reset seq to reject stale poses, but the
      // displayed seq must already read reset (null).
      v.seq = s.seq
      v.landed = simRef.sim.landed
      if (poseBuffer.snapCounter !== v.snapCounter) {
        v.snapCounter = poseBuffer.snapCounter
        prevPos.current = [...v.pos] as Vec3
      }
    } else {
      const st = simRef.sim
      v.pos = [...st.pos] as Vec3; v.vel = [...st.vel] as Vec3
      v.heading = st.heading; v.pitch = st.pitch; v.roll = st.roll
      v.quat = quatFromPose(st.heading, st.pitch, st.roll)
      v.wingSpeed = st.wing_speed; v.landed = st.landed
      v.mode = 'direct'; v.bufferDepth = 0; v.tickAgeMs = 0; v.seq = null
      if (prevPos.current) {
        const jump = Math.hypot(
          v.pos[0] - prevPos.current[0],
          v.pos[1] - prevPos.current[1],
          v.pos[2] - prevPos.current[2])
        if (jump > 4) v.snapCounter += 1
      }
      prevPos.current = [...v.pos] as Vec3
    }
  }, -2)
  return null
}

function CameraRig() {
  const mode = useSimStore(s => s.cameraMode)
  const { camera } = useThree()
  const v = useRef(new THREE.Vector3())
  const tmpP = useRef(new THREE.Vector3())
  const tmpBack = useRef(new THREE.Vector3())
  const tmpLook = useRef(new THREE.Vector3())
  const look = useRef(new THREE.Vector3(0, 1.6, 0))
  const camHeading = useRef(0.3)
  const init = useRef(false)
  const hysteresis = useRef(new CameraBranchHysteresis())
  const seenSnap = useRef(visualPoseRef.snapCounter)
  useFrame((_, rawDt) => {
    if (mode === 'orbit') return
    const dt = Math.min(rawDt, 1 / 30) // frame hitch must not snap the camera
    // Camera follows the interpolated visual pose — the same pose the
    // model renders — never the raw stepped tick pose.
    const st = visualPoseRef
    const p = tmpP.current.set(st.pos[0], st.pos[1], st.pos[2])
    if (st.snapCounter !== seenSnap.current) {
      // Reset/teleport: re-anchor instantly, do not glide across.
      seenSnap.current = st.snapCounter
      init.current = false
      hysteresis.current.reset()
      camHeading.current = st.heading
    }
    // camera heading follows the fly lazily (shortest-arc), so saccades
    // and avoidance banks do not whip the whole world around
    let dh = st.heading - camHeading.current
    dh = Math.atan2(Math.sin(dh), Math.cos(dh))
    camHeading.current += dh * (1 - Math.exp(-2.1 * dt))
    const h = camHeading.current
    if (mode === 'chase') {
      const back = tmpBack.current.set(
        -Math.sin(h) * 6.8 + Math.cos(h) * 1.0, 2.7,
        Math.cos(h) * 6.8 + Math.sin(h) * 1.0)
      const desired = tmpLook.current.copy(p).add(back)
      desired.y = Math.max(desired.y, terrainHeight(desired.x, desired.z) + 1.15)
      const clearRaw = clearCameraPosition(st.pos, [desired.x, desired.y, desired.z],
        useSimStore.getState().obstacles)
      // Branch hysteresis: stop-short vs lift-over must not flip
      // frame-to-frame near an obstacle boundary.
      const clear = hysteresis.current.update(
        st.pos, [desired.x, desired.y, desired.z], clearRaw)
      v.current.set(clear[0], Math.max(clear[1], terrainHeight(clear[0], clear[2]) + 1.0), clear[2])
      if (!init.current) { camera.position.copy(v.current); look.current.copy(p); init.current = true }
      camera.position.lerp(v.current, 1 - Math.exp(-2.9 * dt))
      const lookTarget = tmpBack.current.set(
        p.x + Math.sin(h) * 1.3, p.y + 0.1, p.z - Math.cos(h) * 1.3)
      look.current.lerp(lookTarget, 1 - Math.exp(-3.6 * dt))
      camera.lookAt(look.current)
    } else {
      const eye = tmpBack.current.set(p.x + Math.sin(h) * 0.5, p.y + 0.16, p.z - Math.cos(h) * 0.5)
      camera.position.lerp(eye, 1 - Math.exp(-7 * dt))
      const lookTarget = tmpLook.current.set(
        p.x + Math.sin(h) * 5, p.y - st.pitch * 1.4, p.z - Math.cos(h) * 5)
      look.current.lerp(lookTarget, 1 - Math.exp(-4.5 * dt))
      camera.lookAt(look.current)
    }
  })
  return mode === 'orbit'
    ? <OrbitControls makeDefault target={[0, 1.2, 0]} maxDistance={42} minDistance={1.5} maxPolarAngle={Math.PI * 0.495} enableDamping dampingFactor={0.08} />
    : null
}

/** Gradient sky dome (custom shader, no texture assets). */
function Sky() {
  const mat = useMemo(() => new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: {
      top: { value: new THREE.Color('#5f9fd6') },
      mid: { value: new THREE.Color('#bcd9ea') },
      low: { value: new THREE.Color('#eef0dc') },
    },
    vertexShader: 'varying vec3 vP; void main(){ vP=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
    fragmentShader: `varying vec3 vP; uniform vec3 top; uniform vec3 mid; uniform vec3 low;
      void main(){ float h=normalize(vP).y;
        vec3 c = h>0.18 ? mix(mid,top,smoothstep(0.18,0.75,h)) : mix(low,mid,smoothstep(-0.08,0.18,h));
        gl_FragColor=vec4(c,1.0); }`,
  }), [])
  return <mesh material={mat} renderOrder={-10}><sphereGeometry args={[140, 24, 16]} /></mesh>
}

function Terrain() {
  const placeAt = useSimStore(s => s.placeAt)
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(110, 110, 160, 160)
    g.rotateX(-Math.PI / 2)
    const pos = g.attributes.position as THREE.BufferAttribute
    const colors = new Float32Array(pos.count * 3)
    const cA = new THREE.Color('#5d8a4a'), cB = new THREE.Color('#7fae5c')
    const cC = new THREE.Color('#a9bd6d'), tmp = new THREE.Color()
    const rng = mulberry32(42)
    const jitter = new Float32Array(pos.count)
    for (let i = 0; i < pos.count; i++) jitter[i] = rng()
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i)
      const h = terrainHeight(x, z)
      pos.setY(i, h)
      const patch = 0.5 + 0.5 * Math.sin(x * 0.35 + Math.sin(z * 0.3) * 2.1)
      tmp.copy(cA).lerp(cB, clamp01(0.35 + h * 0.4 + patch * 0.3)).lerp(cC, jitter[i] * 0.18)
      colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b
    }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    g.computeVertexNormals()
    return g
  }, [])
  // Ghost preview: pointer-move writes the resolved ground point to a
  // ref (never React state — no HUD re-render per move). The ghost
  // mesh and placeAt share resolvePlacementPoint, so the ring is
  // exactly where the object lands, edge clamp included.
  const onPointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (useSimStore.getState().placement === 'none') {
      placementGhostRef.point = null
      return
    }
    placementGhostRef.point = resolvePlacementPoint([e.point.x, e.point.y, e.point.z])
  }
  const onPointerOut = () => { placementGhostRef.point = null }
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 5) return // was an orbit drag, not a placement click
    if (useSimStore.getState().placement === 'none') return
    // Place at the ghost point the user is looking at; fall back to
    // the click raycast only if no move preceded it (touch tap).
    const point = placementGhostRef.point ?? [e.point.x, e.point.y, e.point.z] as Vec3
    placeAt(point)
  }
  return (
    <mesh geometry={geo} receiveShadow onClick={onClick}
      onPointerMove={onPointerMove} onPointerOut={onPointerOut}>
      <meshStandardMaterial vertexColors roughness={1}
        {...groundTextures()} normalScale={new THREE.Vector2(0.55, 0.55)} />
    </mesh>
  )
}
const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

/**
 * Placement ghost: translucent preview at the exact resolved ground
 * point — food disc, obstacle rock, or threat marker floating
 * THREAT_SPAWN_HEIGHT above a ground ring with a vertical drop line,
 * so the spawn height is legible before clicking. Driven entirely by
 * refs + useFrame (write-on-change visibility); pointer-move never
 * touches React state. Ring pulse is feedback only and respects
 * prefers-reduced-motion.
 */
function PlacementGhost() {
  const root = useRef<THREE.Group>(null!)
  const food = useRef<THREE.Group>(null!)
  const obstacle = useRef<THREE.Group>(null!)
  const threat = useRef<THREE.Group>(null!)
  const ring = useRef<THREE.Mesh>(null!)
  const reducedMotion = useMemo(
    () => typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches, [])
  useFrame(({ clock }) => {
    const mode = useSimStore.getState().placement
    const point = placementGhostRef.point
    const visible = mode !== 'none' && point !== null
    if (root.current.visible !== visible) root.current.visible = visible
    if (!visible || !point) return
    root.current.position.set(point[0], point[1], point[2])
    if (food.current.visible !== (mode === 'food' || mode === 'bitter')) food.current.visible = mode === 'food' || mode === 'bitter'
    if (obstacle.current.visible !== (mode === 'obstacle')) obstacle.current.visible = mode === 'obstacle'
    if (threat.current.visible !== (mode === 'threat')) threat.current.visible = mode === 'threat'
    const pulse = reducedMotion ? 1 : 1 + Math.sin(clock.elapsedTime * 5) * 0.06
    ring.current.scale.set(pulse, pulse, 1)
    const mat = ring.current.material as THREE.MeshBasicMaterial
    mat.color.set(mode === 'threat' ? '#e5484d' : mode === 'food' ? '#f2a541' : '#35c4dc')
  })
  const ghostMat = (color: string, opacity = 0.45) => (
    <meshStandardMaterial color={color} transparent opacity={opacity}
      depthWrite={false} roughness={0.6} />
  )
  return (
    <group ref={root} visible={false}>
      {/* ground ring at the exact raycast point, snapped to terrain */}
      <mesh ref={ring} position={[0, 0.04, 0]} rotation={[-Math.PI / 2, 0, 0]} renderOrder={60}>
        <ringGeometry args={[0.42, 0.55, 40]} />
        <meshBasicMaterial color="#35c4dc" transparent opacity={0.9}
          depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[0, 0.04, 0]} rotation={[-Math.PI / 2, 0, 0]} renderOrder={60}>
        <circleGeometry args={[0.07, 16]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.9} depthWrite={false} />
      </mesh>
      <group ref={food} visible={false}>
        <mesh position={[0, 0.18, 0]} renderOrder={59}>
          <cylinderGeometry args={[0.34, 0.37, 0.14, 18]} />
          {ghostMat('#e8862e', 0.55)}
        </mesh>
        <mesh position={[0, 0.3, 0]} renderOrder={59}>
          <sphereGeometry args={[0.15, 14, 10]} />
          {ghostMat('#f6c453', 0.55)}
        </mesh>
      </group>
      <group ref={obstacle} visible={false}>
        <mesh position={[0, 0.21, 0]} scale={[1, 0.64, 0.85]}
          rotation={[0.2, 0.6, 0.1]} renderOrder={59}>
          <dodecahedronGeometry args={[0.55, 0]} />
          {ghostMat('#8d9291', 0.5)}
        </mesh>
      </group>
      <group ref={threat} visible={false}>
        {/* vertical drop line: ring → spawn marker */}
        <mesh position={[0, THREAT_SPAWN_HEIGHT / 2, 0]} renderOrder={59}>
          <cylinderGeometry args={[0.015, 0.015, THREAT_SPAWN_HEIGHT, 6]} />
          <meshBasicMaterial color="#e5484d" transparent opacity={0.65} depthWrite={false} />
        </mesh>
        <mesh position={[0, THREAT_SPAWN_HEIGHT, 0]} renderOrder={59}>
          <sphereGeometry args={[0.42, 18, 12]} />
          {ghostMat('#33302e', 0.55)}
        </mesh>
        <mesh position={[0, THREAT_SPAWN_HEIGHT - 0.08, -0.55]}
          rotation={[-Math.PI / 2.4, 0, 0]} renderOrder={59}>
          <coneGeometry args={[0.2, 0.55, 12]} />
          {ghostMat('#c63b32', 0.6)}
        </mesh>
        {[-1, 1].map(s => (
          <mesh key={s} position={[s * 0.85, THREAT_SPAWN_HEIGHT + 0.12, 0.1]}
            rotation={[0, 0, s * 0.35]} renderOrder={59}>
            <boxGeometry args={[1.15, 0.05, 0.42]} />
            {ghostMat('#45413d', 0.5)}
          </mesh>
        ))}
      </group>
    </group>
  )
}

/**
 * Instanced grass blades (cross-quad tapered blades, wind vertex
 * shader, one draw call) + flower heads. Blade count follows the
 * adaptive-DPR tier — quality scaling sheds grass before pixels.
 */
function grassBladeGeometry() {
  // two crossed tapered quads, base at y=0, tip y=1, uv.y = height
  const pos: number[] = [], uv: number[] = [], idx: number[] = []
  const quad = (ax: number, az: number) => {
    const base = pos.length / 3
    const w = 0.035
    pos.push(-ax * w, 0, -az * w, ax * w, 0, az * w, ax * w * 0.25, 1, az * w * 0.25, -ax * w * 0.25, 1, -az * w * 0.25)
    uv.push(0, 0, 1, 0, 1, 1, 0, 1)
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3)
  }
  quad(1, 0); quad(0, 1)
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  g.setIndex(idx)
  g.computeVertexNormals()
  return g
}

function GroundCover({ tier }: { tier: number }) {
  const grass = useRef<THREE.InstancedMesh>(null!)
  const blooms = useRef<THREE.InstancedMesh>(null!)
  const stems = useRef<THREE.InstancedMesh>(null!)
  const maxGrass = grassCountForTier(2)
  const { grassData, bloomData } = useMemo(() => {
    const rng = mulberry32(1234)
    const grassData: { p: Vec3; s: number; r: number; c: THREE.Color }[] = []
    for (let i = 0; i < maxGrass; i++) {
      const a = rng() * Math.PI * 2, r = 1.2 + Math.pow(rng(), 0.62) * 38
      const x = Math.cos(a) * r, z = Math.sin(a) * r
      grassData.push({
        p: [x, terrainHeight(x, z) - 0.02, z],
        s: 0.30 + rng() * 0.42, r: rng() * Math.PI,
        c: new THREE.Color().setHSL(0.27 + rng() * 0.06, 0.52, 0.26 + rng() * 0.18),
      })
    }
    const bloomData: { p: Vec3; c: THREE.Color }[] = []
    const palette = ['#e8e3f2', '#f2c14e', '#d96c8a', '#ffffff', '#b48ce0']
    for (let i = 0; i < 650; i++) {
      const a = rng() * Math.PI * 2, r = 2 + Math.sqrt(rng()) * 30
      const x = Math.cos(a) * r, z = Math.sin(a) * r
      bloomData.push({ p: [x, terrainHeight(x, z) + 0.30 + rng() * 0.18, z], c: new THREE.Color(palette[i % 5]) })
    }
    return { grassData, bloomData }
  }, [maxGrass])
  const bladeGeo = useMemo(grassBladeGeometry, [])
  const grassMat = useMemo(() => {
    const m = new THREE.MeshStandardMaterial({
      roughness: 0.95, side: THREE.DoubleSide,
    })
    m.onBeforeCompile = shader => {
      shader.uniforms.uTime = { value: 0 }
      m.userData.shader = shader
      shader.vertexShader = 'uniform float uTime;\n' + shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         #ifdef USE_INSTANCING
           float swayPhase = instanceMatrix[3][0] * 0.55 + instanceMatrix[3][2] * 0.42;
         #else
           float swayPhase = 0.0;
         #endif
         float bend = clamp(position.y, 0.0, 1.0); bend *= bend;
         transformed.x += (sin(uTime * 1.7 + swayPhase) * 0.055 + 0.035) * bend;
         transformed.z += cos(uTime * 1.3 + swayPhase * 1.3) * 0.035 * bend;`)
    }
    return m
  }, [])
  useFrame(({ clock }) => {
    const sh = grassMat.userData.shader as { uniforms: { uTime: { value: number } } } | undefined
    if (sh) sh.uniforms.uTime.value = clock.elapsedTime
  })
  useEffect(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler()
    const v = new THREE.Vector3(), sc = new THREE.Vector3()
    grassData.forEach((d, i) => {
      e.set(0, d.r, 0); q.setFromEuler(e)
      v.set(d.p[0], d.p[1], d.p[2]); sc.set(d.s * 1.7, d.s, d.s * 1.7)
      m.compose(v, q, sc)
      grass.current.setMatrixAt(i, m)
      grass.current.setColorAt(i, d.c)
    })
    grass.current.instanceMatrix.needsUpdate = true
    if (grass.current.instanceColor) grass.current.instanceColor.needsUpdate = true
    bloomData.forEach((d, i) => {
      q.identity(); v.set(d.p[0], d.p[1], d.p[2]); sc.set(1, 0.72, 1)
      m.compose(v, q, sc)
      blooms.current.setMatrixAt(i, m)
      blooms.current.setColorAt(i, d.c)
      v.set(d.p[0], d.p[1] - 0.17, d.p[2]); sc.set(1, 1, 1)
      m.compose(v, q, sc)
      stems.current.setMatrixAt(i, m)
    })
    blooms.current.instanceMatrix.needsUpdate = true
    stems.current.instanceMatrix.needsUpdate = true
    if (blooms.current.instanceColor) blooms.current.instanceColor.needsUpdate = true
  }, [grassData, bloomData])
  useEffect(() => { grass.current.count = grassCountForTier(tier) }, [tier])
  return <>
    <instancedMesh ref={grass} args={[bladeGeo, grassMat, maxGrass]} frustumCulled={false} />
    <instancedMesh ref={stems} args={[undefined, undefined, bloomData.length]} frustumCulled={false}>
      <cylinderGeometry args={[0.008, 0.012, 0.34, 5]} />
      <meshStandardMaterial color="#3f7038" roughness={0.95} />
    </instancedMesh>
    <instancedMesh ref={blooms} args={[undefined, undefined, bloomData.length]} frustumCulled={false}>
      <sphereGeometry args={[0.05, 8, 6]} />
      <meshStandardMaterial roughness={0.65} />
    </instancedMesh>
  </>
}

/**
 * Background meadow depth (layer 1/4): instanced trees, bushes and
 * rocks in a ring beyond the play area — silhouette depth without
 * per-object draw calls. Trunk/canopy/bush/rock = 4 draw calls.
 */
function BackgroundMeadow() {
  const trunks = useRef<THREE.InstancedMesh>(null!)
  const canopies = useRef<THREE.InstancedMesh>(null!)
  const bushes = useRef<THREE.InstancedMesh>(null!)
  const rocks = useRef<THREE.InstancedMesh>(null!)
  const data = useMemo(() => {
    const rng = mulberry32(60606)
    const place = (n: number, rMin: number, rMax: number) =>
      Array.from({ length: n }, () => {
        const a = rng() * Math.PI * 2, r = rMin + rng() * (rMax - rMin)
        const x = Math.cos(a) * r, z = Math.sin(a) * r
        return { x, z, y: terrainHeight(x, z), s: 0.8 + rng() * 0.9, rot: rng() * 6.28,
          c: new THREE.Color().setHSL(0.29 + rng() * 0.05, 0.42, 0.24 + rng() * 0.13) }
      })
    return {
      // Decorative only -- NOT in the collision obstacle list, so
      // every instance must sit beyond the flyable radius
      // (WORLD_RADIUS 30, soft steering bound 26) or the fly
      // visibly passes through rocks/bushes/trees.
      trees: place(64, 34, 58), bushes: place(130, 33, 54), rocks: place(90, 32, 52),
    }
  }, [])
  const canopyGeo = useMemo(() => {
    const g = new THREE.IcosahedronGeometry(1, 2)
    const pos = g.attributes.position as THREE.BufferAttribute
    const rng = mulberry32(31337)
    const v = new THREE.Vector3()
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i)
      const n = 1 + (Math.sin(v.x * 5.1) + Math.cos(v.y * 4.3 + v.z * 3.7)) * 0.09 + (rng() - 0.5) * 0.05
      v.multiplyScalar(n)
      pos.setXYZ(i, v.x, v.y * 0.88, v.z)
    }
    g.computeVertexNormals()
    return g
  }, [])
  useEffect(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler()
    const v = new THREE.Vector3(), sc = new THREE.Vector3()
    data.trees.forEach((d, i) => {
      e.set(0, d.rot, 0); q.setFromEuler(e)
      v.set(d.x, d.y + 1.5 * d.s, d.z); sc.set(d.s, d.s, d.s)
      m.compose(v, q, sc); trunks.current.setMatrixAt(i, m)
      v.set(d.x, d.y + (3.0 + 1.1) * d.s, d.z); sc.set(1.7 * d.s, 1.9 * d.s, 1.7 * d.s)
      m.compose(v, q, sc); canopies.current.setMatrixAt(i, m)
      canopies.current.setColorAt(i, d.c)
    })
    data.bushes.forEach((d, i) => {
      e.set(0, d.rot, 0); q.setFromEuler(e)
      v.set(d.x, d.y + 0.42 * d.s, d.z); sc.set(0.85 * d.s, 0.62 * d.s, 0.85 * d.s)
      m.compose(v, q, sc); bushes.current.setMatrixAt(i, m)
      bushes.current.setColorAt(i, d.c)
    })
    data.rocks.forEach((d, i) => {
      e.set(d.rot, d.rot * 1.7, 0.2); q.setFromEuler(e)
      v.set(d.x, d.y + 0.10 * d.s, d.z); sc.set(0.4 * d.s, 0.28 * d.s, 0.36 * d.s)
      m.compose(v, q, sc); rocks.current.setMatrixAt(i, m)
    })
    for (const mesh of [trunks, canopies, bushes, rocks]) {
      mesh.current.instanceMatrix.needsUpdate = true
      if (mesh.current.instanceColor) mesh.current.instanceColor.needsUpdate = true
    }
  }, [data])
  return <>
    <instancedMesh ref={trunks} args={[undefined, undefined, data.trees.length]}
      frustumCulled={false} castShadow>
      <cylinderGeometry args={[0.16, 0.30, 3.0, 7]} />
      <meshStandardMaterial {...barkTextures()} roughness={0.95} />
    </instancedMesh>
    <instancedMesh ref={canopies} args={[canopyGeo, undefined, data.trees.length]}
      frustumCulled={false} castShadow>
      <meshStandardMaterial roughness={1} flatShading />
    </instancedMesh>
    <instancedMesh ref={bushes} args={[canopyGeo, undefined, data.bushes.length]}
      frustumCulled={false} castShadow>
      <meshStandardMaterial roughness={1} flatShading />
    </instancedMesh>
    <instancedMesh ref={rocks} args={[undefined, undefined, data.rocks.length]}
      frustumCulled={false} castShadow receiveShadow>
      <dodecahedronGeometry args={[1, 0]} />
      <meshStandardMaterial {...rockTextures()} roughness={0.95} flatShading />
    </instancedMesh>
  </>
}

/** Reflective pond disc in a terrain hollow (env reflection, layer 2). */
function Pond() {
  const x = -13, z = 9
  return <mesh position={[x, terrainHeight(x, z) + 0.06, z]} rotation={[-Math.PI / 2, 0, 0]}
    receiveShadow>
    <circleGeometry args={[3.4, 36]} />
    <meshPhysicalMaterial color="#3d6e7e" roughness={0.08} metalness={0.1}
      clearcoat={0.8} transparent opacity={0.92} />
  </mesh>
}

/** PMREM environment for PBR reflections (generated, no download). */
function EnvLighting() {
  const { gl, scene } = useThree()
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl)
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
    scene.environment = env
    scene.environmentIntensity = 0.38
    return () => { scene.environment = null; env.dispose(); pmrem.dispose() }
  }, [gl, scene])
  return null
}

/** Drifting pollen motes in sunlight. */
function Pollen() {
  const ref = useRef<THREE.Points>(null!)
  const { geo, seeds } = useMemo(() => {
    const rng = mulberry32(77)
    const n = 140
    const arr = new Float32Array(n * 3)
    const seeds = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      arr[i * 3] = (rng() - 0.5) * 36
      arr[i * 3 + 1] = 0.4 + rng() * 3.4
      arr[i * 3 + 2] = (rng() - 0.5) * 36
      seeds[i] = rng() * 6.28
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3))
    return { geo, seeds }
  }, [])
  useFrame(({ clock }, dt) => {
    const pos = geo.attributes.position as THREE.BufferAttribute
    const t = clock.elapsedTime
    for (let i = 0; i < seeds.length; i++) {
      let x = pos.getX(i) + (0.55 * 0.35 + Math.sin(t * 0.7 + seeds[i]) * 0.08) * dt
      let z = pos.getZ(i) + 0.22 * 0.35 * dt
      if (x > 19) x = -19
      if (z > 19) z = -19
      pos.setX(i, x); pos.setZ(i, z)
      pos.setY(i, pos.getY(i) + Math.sin(t + seeds[i]) * 0.03 * dt)
    }
    pos.needsUpdate = true
  })
  return <points ref={ref} geometry={geo}>
    <pointsMaterial color="#fff6d8" size={0.035} transparent opacity={0.5} depthWrite={false} />
  </points>
}

/** Wind sway wrapper — only bush/tree/flower mount a useFrame, so a
 *  meadow full of placed rocks costs no per-frame callbacks. */
function SwayGroup({ id, position, children }: {
  id: number; position: Vec3; children: React.ReactNode
}) {
  const ref = useRef<THREE.Group>(null!)
  useFrame(({ clock }) => {
    const t = clock.elapsedTime
    ref.current.rotation.z = Math.sin(t * 1.1 + id) * 0.02
    ref.current.rotation.x = Math.cos(t * 0.9 + id * 1.7) * 0.015
  })
  return <group ref={ref} position={position}>{children}</group>
}

function ObstacleMesh({ o }: { o: Obstacle }) {
  const [x, y, z] = o.pos
  if (o.kind === 'rock') return (
    <mesh position={[x, y + o.height * 0.38, z]} scale={[1, o.height / (o.radius * 1.6), 0.85]}
      rotation={[0.2, o.id * 1.3, 0.1]} castShadow receiveShadow>
      <dodecahedronGeometry args={[o.radius, 0]} />
      <meshStandardMaterial {...rockTextures()} roughness={0.95} flatShading />
    </mesh>
  )
  if (o.kind === 'post') return (
    <group position={[x, y, z]}>
      <mesh position={[0, o.height / 2, 0]} castShadow>
        <cylinderGeometry args={[0.07, 0.09, o.height, 8]} />
        <meshStandardMaterial {...barkTextures()} roughness={0.92} />
      </mesh>
      <mesh position={[0, o.height * 0.72, 0]} rotation={[0, 0.35, Math.PI / 2]} castShadow>
        <cylinderGeometry args={[0.03, 0.03, 1.45, 6]} />
        <meshStandardMaterial color="#8a6a48" roughness={0.9} />
      </mesh>
    </group>
  )
  if (o.kind === 'branch') return (
    // Fallen log resting ON the terrain: axis horizontal (yaw only),
    // centre at mean radius height, slight tilt matching the taper
    // (0.10 → 0.05 over 1.7 m) so both ends touch ground. The old
    // rotation pitched one end into the air — a floating log.
    <group position={[x, y, z]} rotation={[0, o.id * 0.9, 0]}>
      <mesh position={[0, 0.075, 0]} rotation={[0, 0, Math.PI / 2 - 0.029]}
        castShadow receiveShadow>
        <cylinderGeometry args={[0.05, 0.1, 1.7, 7]} />
        <meshStandardMaterial {...barkTextures()} roughness={0.95} />
      </mesh>
      <mesh position={[0.35, 0.16, 0.08]} rotation={[0.5, 0, -0.9]} castShadow>
        <cylinderGeometry args={[0.02, 0.035, 0.55, 6]} />
        <meshStandardMaterial color="#7a5c3e" roughness={0.95} />
      </mesh>
    </group>
  )
  if (o.kind === 'flower') return (
    <SwayGroup id={o.id} position={[x, y, z]}>
      <mesh position={[0, o.height / 2, 0]} castShadow>
        <cylinderGeometry args={[0.025, 0.035, o.height, 6]} />
        <meshStandardMaterial color="#3f7038" roughness={0.9} />
      </mesh>
      {[0, 1, 2, 3, 4].map(i => (
        <mesh key={i} position={[Math.cos(i * 1.257) * 0.16, o.height + 0.04, Math.sin(i * 1.257) * 0.16]} castShadow>
          <sphereGeometry args={[0.11, 10, 8]} />
          <meshStandardMaterial color={o.id % 2 ? '#d96c8a' : '#f2c14e'} roughness={0.65} />
        </mesh>
      ))}
      <mesh position={[0, o.height + 0.07, 0]}>
        <sphereGeometry args={[0.09, 10, 8]} />
        <meshStandardMaterial color="#7a4a1e" roughness={0.8} />
      </mesh>
    </SwayGroup>
  )
  if (o.kind === 'bush') return (
    <SwayGroup id={o.id} position={[x, y, z]}>
      {[[0, 0.58, 0, 0.72], [0.45, 0.42, 0.22, 0.5], [-0.42, 0.46, -0.18, 0.54], [0.08, 0.88, -0.12, 0.48]].map((b, i) => (
        <mesh key={i} position={[b[0] * o.radius, b[1] * o.height, b[2] * o.radius]}
          scale={[1, 0.85, 1]} castShadow receiveShadow>
          <icosahedronGeometry args={[b[3] * o.radius, 1]} />
          <meshStandardMaterial color={i % 2 ? '#4a7a3e' : '#3c6b34'} roughness={1} flatShading />
        </mesh>
      ))}
    </SwayGroup>
  )
  // tree
  return (
    <group position={[x, y, z]}>
      <mesh position={[0, o.height * 0.32, 0]} castShadow>
        <cylinderGeometry args={[o.radius * 0.5, o.radius * 0.85, o.height * 0.72, 8]} />
        <meshStandardMaterial {...barkTextures()} roughness={0.95} />
      </mesh>
      <SwayGroup id={o.id} position={[0, o.height * 0.72, 0]}>
        {[[0, 0.75, 0, 1.05], [0.65, 0.38, 0.22, 0.75], [-0.6, 0.45, -0.18, 0.8], [0.1, 1.3, -0.15, 0.72]].map((b, i) => (
          <mesh key={i} position={[b[0], b[1], b[2]]} castShadow>
            <icosahedronGeometry args={[b[3], 1]} />
            <meshStandardMaterial color={i % 2 ? '#527f42' : '#406e35'} roughness={1} flatShading />
          </mesh>
        ))}
      </SwayGroup>
    </group>
  )
}

/** Food: fruit slice + sugar droplet + rising odor plume particles. */
function FoodMesh({ pos, id }: { pos: Vec3; id: number }) {
  const plume = useRef<THREE.Points>(null!)
  const geo = useMemo(() => {
    const rng = mulberry32(id * 31 + 5)
    const n = 72
    const arr = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      arr[i * 3] = (rng() - 0.5) * 0.5
      arr[i * 3 + 1] = rng() * 1.7
      arr[i * 3 + 2] = (rng() - 0.5) * 0.5
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3))
    return g
  }, [id])
  useFrame((_, dt) => {
    const attr = geo.attributes.position as THREE.BufferAttribute
    for (let i = 0; i < attr.count; i++) {
      let y = attr.getY(i) + dt * 0.42
      let x = attr.getX(i) + dt * 0.55 * 0.55 // plume drifts downwind
      let z = attr.getZ(i) + dt * 0.22 * 0.55
      if (y > 1.8) { y = 0; x = (Math.random() - 0.5) * 0.4; z = (Math.random() - 0.5) * 0.4 }
      attr.setXYZ(i, x, y, z)
    }
    attr.needsUpdate = true
  })
  return (
    <group position={pos}>
      <mesh position={[0, -0.14, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.34, 0.37, 0.14, 18]} />
        <meshStandardMaterial color="#e8862e" roughness={0.55} />
      </mesh>
      <mesh position={[0, -0.04, 0]}>
        <cylinderGeometry args={[0.29, 0.29, 0.05, 18]} />
        <meshStandardMaterial color="#f6c453" roughness={0.4} />
      </mesh>
      <mesh position={[0.12, 0.05, 0.08]}>
        <sphereGeometry args={[0.13, 16, 12]} />
        <meshStandardMaterial color="#fff3d6" roughness={0.15} transparent opacity={0.85} />
      </mesh>
      <points ref={plume} geometry={geo}>
        <pointsMaterial color="#f2a541" size={0.17} transparent opacity={0.32} depthWrite={false} blending={THREE.AdditiveBlending} sizeAttenuation />
      </points>
    </group>
  )
}

/**
 * Predator mesh. Position source is currentThreatPos(): the backend
 * payload position in live connectome mode (previously it read the
 * local swoop ref, which never updates live — an invisible threat),
 * the local swoop position in browser-owned/mock modes. Distinct
 * silhouette: dark body, red beak, flapping wings, ground shadow
 * disc + red ring so its XZ is readable from any camera.
 */
function ThreatMesh() {
  const ref = useRef<THREE.Group>(null!)
  const shadow = useRef<THREE.Group>(null!)
  const wingL = useRef<THREE.Mesh>(null!)
  const wingR = useRef<THREE.Mesh>(null!)
  useFrame(({ clock }) => {
    const t = clock.elapsedTime
    const p = currentThreatPos()
    if (!p) { ref.current.visible = false; shadow.current.visible = false; return }
    ref.current.visible = true; shadow.current.visible = true
    ref.current.position.set(p[0], p[1] + Math.sin(t * 9) * 0.06, p[2])
    const st = visualPoseRef
    ref.current.lookAt(st.pos[0], st.pos[1], st.pos[2])
    shadow.current.position.set(p[0], terrainHeight(p[0], p[2]) + 0.03, p[2])
    const flap = Math.sin(t * 14) * 0.45
    wingL.current.rotation.z = -0.35 - flap
    wingR.current.rotation.z = 0.35 + flap
  })
  return <>
    <group ref={ref}>
      <mesh castShadow>
        <sphereGeometry args={[0.42, 20, 14]} />
        <meshStandardMaterial color="#26221f" roughness={0.55} />
      </mesh>
      <mesh position={[0, 0.18, -0.3]} castShadow>
        <sphereGeometry args={[0.24, 16, 12]} />
        <meshStandardMaterial color="#33302e" roughness={0.6} />
      </mesh>
      <mesh position={[0, 0.08, -0.62]} rotation={[-Math.PI / 2.4, 0, 0]} castShadow>
        <coneGeometry args={[0.17, 0.6, 12]} />
        <meshStandardMaterial color="#c63b32" roughness={0.45} />
      </mesh>
      {[-1, 1].map(s => (
        <mesh key={s} position={[s * 0.16, 0.26, -0.48]}>
          <sphereGeometry args={[0.055, 10, 8]} />
          <meshStandardMaterial color="#e5484d" roughness={0.3} emissive="#7a1418" />
        </mesh>
      ))}
      <mesh ref={wingL} position={[-0.85, 0.12, 0.1]} castShadow>
        <boxGeometry args={[1.15, 0.05, 0.42]} />
        <meshStandardMaterial color="#45413d" roughness={0.7} />
      </mesh>
      <mesh ref={wingR} position={[0.85, 0.12, 0.1]} castShadow>
        <boxGeometry args={[1.15, 0.05, 0.42]} />
        <meshStandardMaterial color="#45413d" roughness={0.7} />
      </mesh>
      <mesh position={[0, 0.02, 0.55]} rotation={[0.35, 0, 0]} castShadow>
        <boxGeometry args={[0.5, 0.04, 0.55]} />
        <meshStandardMaterial color="#33302e" roughness={0.7} />
      </mesh>
    </group>
    <group ref={shadow}>
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.85, 24]} />
        <meshBasicMaterial color="#1c2a1a" transparent opacity={0.32} depthWrite={false} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0]} renderOrder={55}>
        <ringGeometry args={[0.85, 0.97, 32]} />
        <meshBasicMaterial color="#e5484d" transparent opacity={0.75}
          depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
    </group>
  </>
}


/**
 * Diegetic compound-eye sightlines: the same 7 analytic rays the
 * engine senses with, drawn from the head. Cyan = clear, amber =
 * obstacle in range (line stops at the hit), red = threat vector.
 * Geometry buffers are preallocated and rewritten in useFrame —
 * no React state, no per-frame allocation beyond scratch vectors.
 */
function Sightlines() {
  const showRays = useSimStore(s => s.showRays)
  const threatActive = useSimStore(s => s.threatActive)
  const { geo, threatGeo } = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(7 * 2 * 3), 3))
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(7 * 2 * 3), 3))
    const threatGeo = new THREE.BufferGeometry()
    threatGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * 3), 3))
    return { geo, threatGeo }
  }, [])
  const clear = useMemo(() => new THREE.Color('#35c4dc'), [])
  const hit = useMemo(() => new THREE.Color('#e8a33d'), [])
  useFrame(() => {
    const st = visualPoseRef
    const pos = geo.attributes.position as THREE.BufferAttribute
    const col = geo.attributes.color as THREE.BufferAttribute
    // backend ticks carry ray_distances; browser fallback senses locally
    const telem = useSimStore.getState().sensory.ray_distances
    const rays = telem.length === 7 ? telem
      : castVisionRays(st.pos, st.heading, useSimStore.getState().obstacles)
    // (origin/heading are the visual pose, so rays stay glued to the head)
    const ox = st.pos[0] + Math.sin(st.heading) * 0.35
    const oy = st.pos[1] + 0.05
    const oz = st.pos[2] - Math.cos(st.heading) * 0.35
    RAY_OFFSETS.forEach((off, i) => {
      const d = rays[i]
      const len = Number.isFinite(d) ? Math.min(d, RAY_RANGE) : RAY_RANGE
      const h = st.heading + off
      pos.setXYZ(i * 2, ox, oy, oz)
      pos.setXYZ(i * 2 + 1,
        ox + Math.sin(h) * len, oy - len * 0.06, oz - Math.cos(h) * len)
      const c = Number.isFinite(d) ? hit : clear
      const fade = Number.isFinite(d) ? 0.95 : 0.28
      col.setXYZ(i * 2, c.r * fade, c.g * fade, c.b * fade)
      col.setXYZ(i * 2 + 1, c.r * fade * 0.35, c.g * fade * 0.35, c.b * fade * 0.35)
    })
    pos.needsUpdate = true; col.needsUpdate = true
    const tp = threatGeo.attributes.position as THREE.BufferAttribute
    // Threat line ends at the actual threat position (payload pos in
    // live mode, local swoop pos otherwise) — same point as the mesh.
    const threat = currentThreatPos() ?? st.pos
    tp.setXYZ(0, st.pos[0], st.pos[1], st.pos[2])
    tp.setXYZ(1, threat[0], threat[1], threat[2])
    tp.needsUpdate = true
  })
  if (!showRays) return null
  return <>
    <lineSegments geometry={geo} frustumCulled={false} renderOrder={50}>
      <lineBasicMaterial vertexColors transparent opacity={0.85} depthWrite={false} />
    </lineSegments>
    {threatActive && (
      <lineSegments geometry={threatGeo} frustumCulled={false} renderOrder={51}>
        <lineBasicMaterial color="#e5484d" transparent opacity={0.9} depthWrite={false} />
      </lineSegments>
    )}
  </>
}

const SHADOW_HALF_EXTENT = 16
const SHADOW_MAP_SIZE = 2048

/**
 * Directional sun whose shadow camera follows the fly, snapped to
 * whole shadow-map texels in light space so shadow edges stop
 * shimmering/crawling. 2048 map over the same 32 m ortho box as
 * before (was 1024 static at origin).
 */
function SunRig({ lightOn }: { lightOn: boolean }) {
  const light = useRef<THREE.DirectionalLight>(null!)
  const { scene } = useThree()
  useEffect(() => {
    const l = light.current
    scene.add(l.target)
    return () => { scene.remove(l.target) }
  }, [scene])
  useFrame(() => {
    const l = light.current
    if (!l) return
    const dir: Vec3 = lightOn ? [16, 22, 9] : [-12, 14, -8]
    const len = Math.hypot(...dir)
    const unit: Vec3 = [dir[0] / len, dir[1] / len, dir[2] / len]
    const centre = snapToShadowTexel(
      visualPoseRef.pos, unit, SHADOW_HALF_EXTENT, SHADOW_MAP_SIZE)
    l.position.set(
      centre[0] + unit[0] * 34, centre[1] + unit[1] * 34, centre[2] + unit[2] * 34)
    l.target.position.set(centre[0], centre[1], centre[2])
    l.target.updateMatrixWorld()
  })
  return (
    <directionalLight
      ref={light}
      intensity={lightOn ? 2.5 : 0.65}
      castShadow
      shadow-mapSize={[SHADOW_MAP_SIZE, SHADOW_MAP_SIZE]}
      shadow-camera-left={-SHADOW_HALF_EXTENT} shadow-camera-right={SHADOW_HALF_EXTENT}
      shadow-camera-top={SHADOW_HALF_EXTENT} shadow-camera-bottom={-SHADOW_HALF_EXTENT}
      shadow-camera-near={1}
      shadow-camera-far={80}
      shadow-bias={-0.0004}
      shadow-normalBias={0.02}
    />
  )
}

/** Adaptive DPR: sustained-fps tiers with hysteresis/cooldown
 *  (sim/quality). React re-renders only on an actual tier change. */
function AdaptiveQuality({ onTier }: { onTier: (dpr: number) => void }) {
  const q = useRef(initialQuality(performance.now()))
  const ema = useRef(60)
  const acc = useRef(0)
  useFrame((_, dt) => {
    if (dt > 0 && dt < 0.25) ema.current += (1 / dt - ema.current) * 0.05
    acc.current += dt
    if (acc.current < 0.5) return
    acc.current = 0
    const next = nextQuality(q.current, ema.current, performance.now())
    if (next.tier !== q.current.tier) onTier(DPR_TIERS[next.tier])
    q.current = next
  })
  return null
}

/**
 * Mission markers: target rings/pillars, obstacle gates and the
 * flown path trace, all from the backend mission payload. Pure
 * rendering of scored ground truth -- markers never steer the fly.
 * Sugar = amber, bitter = coral, gate passed = meadow green,
 * next gate = accent, trace = accent line at flight height.
 */
function MissionMarkers() {
  const mission = useSimStore(s => s.mission)
  const traceGeo = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position',
      new THREE.BufferAttribute(new Float32Array(400 * 3), 3))
    g.setDrawRange(0, 0)
    return g
  }, [])
  const traceLine = useMemo(() => new THREE.Line(
    traceGeo,
    new THREE.LineBasicMaterial({ color: '#35c4dc', transparent: true,
      opacity: 0.65, depthWrite: false })), [traceGeo])
  useEffect(() => {
    const attr = traceGeo.attributes.position as THREE.BufferAttribute
    const pts = mission.trace.slice(-400)
    pts.forEach((pt, i) => attr.setXYZ(i, pt[0], pt[1], pt[2]))
    traceGeo.setDrawRange(0, pts.length)
    attr.needsUpdate = true
    traceGeo.computeBoundingSphere()
  }, [mission.trace, traceGeo])
  if (mission.phase === 'idle') return null
  const nextGate = mission.gates.findIndex(g => !g.passed)
  return (
    <group>
      {mission.targets.map((t, i) => {
        const color = t.kind === 'bitter' ? '#f0766b' : '#e8a33d'
        const gy = terrainHeight(t.pos[0], t.pos[2])
        return (
          <group key={i} position={[t.pos[0], gy, t.pos[2]]}>
            <mesh position={[0, 0.04, 0]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.55, 0.72, 40]} />
              <meshBasicMaterial color={color} transparent opacity={0.9}
                side={THREE.DoubleSide} depthWrite={false} />
            </mesh>
            <mesh position={[0, 1.5, 0]}>
              <cylinderGeometry args={[0.05, 0.05, 3, 8]} />
              <meshBasicMaterial color={color} transparent opacity={0.35}
                depthWrite={false} />
            </mesh>
          </group>
        )
      })}
      {mission.gates.map((g, i) => {
        const gy = terrainHeight(g.x, g.z)
        const color = g.passed ? '#4cc38a'
          : i === nextGate ? '#35c4dc' : '#7d97a8'
        return (
          <group key={i} position={[g.x, gy, g.z]}>
            <mesh position={[0, 1.35, 0]}>
              <torusGeometry args={[g.radius, 0.045, 10, 44]} />
              <meshBasicMaterial color={color} transparent
                opacity={g.passed ? 0.55 : 0.95} depthWrite={false} />
            </mesh>
            {[-1, 1].map(side => (
              <mesh key={side}
                position={[side * g.radius, 0.65, 0]}>
                <cylinderGeometry args={[0.04, 0.04, 1.3, 8]} />
                <meshBasicMaterial color={color} transparent
                  opacity={0.8} depthWrite={false} />
              </mesh>
            ))}
          </group>
        )
      })}
      {mission.trace.length > 1 && <primitive object={traceLine} />}
    </group>
  )
}

export default function FlyEnvironment() {
  const [dpr, setDpr] = useState<number>(DPR_TIERS[DPR_TIERS.length - 1])
  const obstacles = useSimStore(s => s.obstacles)
  const foods = useSimStore(s => s.foods)
  const threatActive = useSimStore(s => s.threatActive)
  const lightOn = useSimStore(s => s.lightOn)
  useEffect(() => { document.title = 'Fly-LLM-Brain — outdoor Drosophila simulator' }, [])
  return (
    <Canvas shadows dpr={dpr} camera={{ position: [5.5, 4.2, 13], fov: 45, near: 0.1, far: 220 }} gl={{ antialias: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.08 }}>
      <fog attach="fog" args={['#cfe0e4', 38, 105]} />
      <Sky />
      <ambientLight intensity={lightOn ? 0.55 : 0.3} />
      <hemisphereLight args={['#bcd9ea', '#5d7a4a', lightOn ? 0.75 : 0.4]} />
      <SunRig lightOn={lightOn} />
      <Terrain />
      <PlacementGhost />
      <GroundCover tier={Math.max(0, DPR_TIERS.indexOf(dpr as typeof DPR_TIERS[number]))} />
      <BackgroundMeadow />
      <Pond />
      <EnvLighting />
      <Pollen />
      {obstacles.map((o, i) => <ObstacleMesh key={`${o.id}-${i}`} o={o} />)}
      {foods.map((f, i) => <FoodMesh key={`${f.id}-${i}`} id={f.id} pos={f.pos} />)}
      {threatActive && <ThreatMesh />}
      <MissionMarkers />
      <FlyModel />
      <Sightlines />
      <MockEngine />
      <PoseDriver />
      <CameraRig />
      <AdaptiveQuality onTier={setDpr} />
    </Canvas>
  )
}
