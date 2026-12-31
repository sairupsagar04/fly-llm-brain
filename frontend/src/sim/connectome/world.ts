/**
 * TypeScript port of flybrain/world.py sense() +
 * channels_from_sensory() + step_body(), so the browser-worker
 * connectome perceives and moves through the same meadow the
 * backend fly does (7 descending vision rays + sector term,
 * soft-capped bilateral odor, modelled taste, substepped collision
 * clamp, landing/feeding rules). Parity vs a Python fixture is
 * asserted in rateSim.test.ts.
 *
 * This is body/sensing physics only. Steering comes from the
 * connectome decoder commands passed in; state labels are UI
 * labelling derived from sensory levels + commands, as in Python.
 */
import {
  terrainHeight, WORLD_RADIUS,
  type Food, type Obstacle, type Sensory, type Vec3,
} from '../engine'
import type { Channels, Commands } from './rateSim'

export const WIND: Vec3 = [0.55, 0, 0.22]
export const RAY_OFFSETS = [-1.15, -0.6, -0.22, 0, 0.22, 0.6, 1.15]
export const RAY_RANGE = 5.0
export const RAY_DOWN_SLOPE = 0.55
export const ODOR_CAP = 0.85
export const VISION_HALF_ANGLE = 1.6
export const TASTE_RANGE = 2.0
export const FEEDING_RANGE = 0.9
const COLLISION_MAX_CORRECTION_M = 0.30
const COLLISION_SUBSTEP_M = 0.05
const COLLISION_IMPULSE_GAIN = 2.0
const COLLISION_IMPULSE_MAX = 0.6
const COLLISION_IMPULSE_TAU_S = 0.12
const COLLISION_CORRECTION_TICKS = 3

const clamp = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v))
const dist3 = (a: Vec3, b: Vec3) =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
const wrapAngle = (d: number) =>
  ((d + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI

export interface WorldState {
  obstacles: Obstacle[]
  foods: Food[]
  threat: Vec3 | null
  threatUntil: number
  movingDot: Vec3 | null
  movingDotVel: Vec3
  movingDotTurn: number
  lightOn: boolean
  pos: Vec3; vel: Vec3
  heading: number; pitch: number; roll: number
  turnRate: number; speedSmooth: number; vySmooth: number
  wingSpeed: number
  time: number; tick: number
  landed: boolean; landedKind: string; takeoffAt: number
  state: string
  pendingCorrection: [number, number]
  pendingCorrectionTicks: number
  impulseVel: [number, number]
  collisions: number
  privateCollisionCooldown: number
}

export function createWorld(
  obstacles: Obstacle[], foods: Food[],
  start: Vec3 = [0, 1.6, 6], heading = 0.3,
): WorldState {
  return {
    obstacles, foods, threat: null, threatUntil: 0,
    movingDot: null, movingDotVel: [0, 0, 0], movingDotTurn: 0,
    lightOn: true,
    pos: [...start] as Vec3, vel: [0, 0, -1],
    heading, pitch: 0, roll: 0,
    turnRate: 0, speedSmooth: 1.6, vySmooth: 0, wingSpeed: 1,
    time: 0, tick: 0, landed: false, landedKind: '', takeoffAt: 0,
    state: 'CRUISING',
    pendingCorrection: [0, 0], pendingCorrectionTicks: 0,
    impulseVel: [0, 0], collisions: 0, privateCollisionCooldown: 0,
  }
}

function odorAt(point: Vec3, foods: Food[]): number {
  let survive = 1.0
  for (const f of foods) {
    const dx = point[0] - f.pos[0]
    const dy = point[1] - f.pos[1]
    const dz = point[2] - f.pos[2]
    const along = dx * WIND[0] + dz * WIND[2]
    const stretch = along > 0 ? 0.45 : 1.25
    const d2 = (dx * dx + dz * dz) * stretch + dy * dy * 2.2
    let a = 1.0 / (1.0 + d2 / 6.5)
    a = a / (1.0 + a * (1.0 / ODOR_CAP - 1.0))
    survive *= Math.max(0.0, 1.0 - a / ODOR_CAP)
  }
  return ODOR_CAP * (1.0 - survive)
}

function taste(world: WorldState): {
  sweet: number; bitter: number; bitterSide: number; feeding: number
} {
  let sweet = 0, bitter = 0, bitterSide = 0
  let dSugar = Infinity
  for (const f of world.foods) {
    const d = dist3(world.pos, f.pos)
    const level = clamp(1.0 - d / TASTE_RANGE)
    if (f.kind === 'bitter') {
      if (level > bitter) {
        bitter = level
        const bearing = Math.atan2(
          f.pos[0] - world.pos[0], -(f.pos[2] - world.pos[2]))
        bitterSide = clamp(wrapAngle(bearing - world.heading) / 1.2, -1, 1)
      }
    } else {
      sweet = Math.max(sweet, level)
      dSugar = Math.min(dSugar, d)
    }
  }
  let feeding = Number.isFinite(dSugar)
    ? clamp(1.0 - dSugar / FEEDING_RANGE) * (1.0 - bitter) : 0
  if (world.landed && world.landedKind === 'sugar') {
    feeding = Math.max(feeding, 0.9 * (1.0 - bitter))
  }
  return { sweet, bitter, bitterSide, feeding }
}

const verticalFactor = (posY: number, top: number) =>
  clamp(1.0 - Math.max(0.0, (posY - 0.35) - top) / 0.8, 0.1, 1.0)

export interface WorldSensory extends Sensory {
  prox: number
  threat_side: number
  bitter_side: number
  moving_dot_strength: number
  moving_dot_side: number
  moving_dot_distance_m: number | null
}

/** world.sense() — identical formulas and constants. */
export function senseWorld(world: WorldState): WorldSensory {
  const pos = world.pos, heading = world.heading
  const rays: number[] = []
  const rayProx: number[] = []
  for (const off of RAY_OFFSETS) {
    const dx = Math.sin(heading + off), dz = -Math.cos(heading + off)
    let best = Infinity, bestProx = 0
    for (const o of world.obstacles) {
      const ox = o.pos[0] - pos[0], oz = o.pos[2] - pos[2]
      const tca = ox * dx + oz * dz
      if (tca < 0) continue
      const d2 = ox * ox + oz * oz - tca * tca
      const r = o.radius + 0.15
      if (d2 > r * r) continue
      let t = tca - Math.sqrt(r * r - d2)
      if (t < 0 || t > RAY_RANGE) continue
      const top = o.pos[1] + o.height + 0.1
      if (pos[1] - t * RAY_DOWN_SLOPE > top) {
        const tTop = (pos[1] - top) / RAY_DOWN_SLOPE
        if (tTop > tca + Math.sqrt(r * r - d2) || tTop > RAY_RANGE) {
          continue
        }
        t = tTop
      }
      best = Math.min(best, t)
      bestProx = Math.max(bestProx, clamp(1 - t / RAY_RANGE) *
        verticalFactor(pos[1], o.pos[1] + o.height))
    }
    rays.push(best)
    rayProx.push(bestProx)
  }
  const proxOf = (d: number) =>
    Number.isFinite(d) ? clamp(1 - d / RAY_RANGE) : 0
  const rx = Math.cos(heading), rz = Math.sin(heading)
  let odorLeft = odorAt(
    [pos[0] - rx * 0.22, pos[1], pos[2] - rz * 0.22], world.foods)
  let odorRight = odorAt(
    [pos[0] + rx * 0.22, pos[1], pos[2] + rz * 0.22], world.foods)
  let looming = 0, threatSide = 0
  if (world.threat && world.time < world.threatUntil) {
    const d = dist3(pos, world.threat)
    looming = clamp((4.2 - d) / 4.2)
    const bearing = Math.atan2(
      world.threat[0] - pos[0], -(world.threat[2] - pos[2]))
    threatSide = clamp(wrapAngle(bearing - heading) / 1.2, -1, 1)
  }
  // Moving dot (world.py): vision at 0.25 weight + scented-lure
  // bilateral odor, no looming. Vision alone reads as avoidance
  // (measured chase timeout on the backend), hence the lure.
  let dotStrength = 0, dotSide = 0
  let dotDistance: number | null = null
  if (world.movingDot) {
    dotDistance = dist3(pos, world.movingDot)
    dotStrength = clamp((6.0 - dotDistance) / 6.0)
    const bearing = Math.atan2(
      world.movingDot[0] - pos[0], -(world.movingDot[2] - pos[2]))
    dotSide = clamp(wrapAngle(bearing - heading) / 1.2, -1, 1)
    const dotOdor = dotStrength * 0.9
    odorLeft = Math.max(odorLeft, dotOdor * clamp(-dotSide + 0.5))
    odorRight = Math.max(odorRight, dotOdor * clamp(dotSide + 0.5))
  }
  const ground = clamp(1 - (pos[1] - terrainHeight(pos[0], pos[2])) / 2.2)
  let visionLeft = Math.max(rayProx[0], rayProx[1], rayProx[2] * 0.8,
    looming * clamp(-threatSide + 0.35),
    dotStrength * 0.25 * clamp(-dotSide + 0.35))
  let visionCenter = Math.max(rayProx[2], rayProx[3], rayProx[4],
    dotStrength * 0.25 * clamp(1.0 - Math.abs(dotSide)))
  let visionRight = Math.max(rayProx[6], rayProx[5], rayProx[4] * 0.8,
    looming * clamp(threatSide + 0.35),
    dotStrength * 0.25 * clamp(dotSide + 0.35))
  for (const o of world.obstacles) {
    const ox = o.pos[0] - pos[0], oz = o.pos[2] - pos[2]
    const distXz = Math.hypot(ox, oz)
    const bearing = Math.atan2(ox, -oz)
    const diff = wrapAngle(bearing - heading)
    const alpha = Math.atan2(o.radius + 0.15, Math.max(distXz, 0.05))
    if (Math.abs(diff) > VISION_HALF_ANGLE + alpha) continue
    let edge = Math.max(0.0, distXz - (o.radius + 0.15))
    const top = o.pos[1] + o.height + 0.1
    if (pos[1] > top) {
      const tTop = (pos[1] - top) / RAY_DOWN_SLOPE
      if (tTop > distXz + o.radius + 0.15) continue
      edge = Math.max(edge, tTop)
    }
    if (edge > RAY_RANGE) continue
    let p = proxOf(edge) * verticalFactor(pos[1], o.pos[1] + o.height)
    p *= clamp(1.0 - (Math.abs(diff) - 1.15) / 0.6, 0.25, 1.0)
    const wLeft = clamp((-diff - 0.05) / 0.55)
    const wRight = clamp((diff - 0.05) / 0.55)
    const wCenter = clamp(1.0 - Math.abs(diff) / 0.6)
    visionLeft = Math.max(visionLeft, p * wLeft)
    visionRight = Math.max(visionRight, p * wRight)
    visionCenter = Math.max(visionCenter, p * wCenter)
  }
  const t = taste(world)
  return {
    vision_left: visionLeft, vision_center: visionCenter,
    vision_right: visionRight, looming,
    odor_left: odorLeft, odor_right: odorRight,
    odor: Math.max(odorLeft, odorRight),
    ground, light: world.lightOn ? 0.85 : 0.15,
    ray_distances: rays,
    taste_sweet: t.sweet, taste_bitter: t.bitter, feeding: t.feeding,
    prox: Math.max(visionLeft, visionCenter, visionRight),
    threat_side: threatSide, bitter_side: t.bitterSide,
    moving_dot_strength: dotStrength, moving_dot_side: dotSide,
    moving_dot_distance_m: dotDistance,
  }
}

/** world.channels_from_sensory() — tonic vision_center from light,
 *  gustatory = taste intensity (valence stays interface-labelled). */
export function channelsFromSensory(s: WorldSensory): Channels {
  return {
    vision_left: s.vision_left,
    vision_center: Math.max(s.vision_center, s.light * 0.3),
    vision_right: s.vision_right,
    looming: s.looming,
    odor_left: s.odor_left,
    odor_right: s.odor_right,
    gustatory: Math.max(s.taste_sweet ?? 0, s.taste_bitter ?? 0),
    taste_sweet: s.taste_sweet ?? 0,
    taste_bitter: s.taste_bitter ?? 0,
    bitter_side: s.bitter_side,
    feeding: s.feeding ?? 0,
    mechanosensory: clamp(s.looming * 0.5),
  }
}

/** world.step_body() — integrate one tick from decoder commands. */
export function stepBody(
  world: WorldState, commands: Commands, sensory: WorldSensory,
  dt: number,
): string {
  world.time += dt
  world.tick += 1
  world.privateCollisionCooldown =
    Math.max(0, world.privateCollisionCooldown - dt)
  if (world.movingDot) {
    if (world.movingDotTurn) {
      const a = world.movingDotTurn * dt
      const vx = world.movingDotVel[0], vz = world.movingDotVel[2]
      world.movingDotVel[0] = vx * Math.cos(a) - vz * Math.sin(a)
      world.movingDotVel[2] = vx * Math.sin(a) + vz * Math.cos(a)
    }
    world.movingDot = [
      world.movingDot[0] + world.movingDotVel[0] * dt,
      world.movingDot[1] + world.movingDotVel[1] * dt,
      world.movingDot[2] + world.movingDotVel[2] * dt,
    ]
    for (const axis of [0, 2] as const) {
      if (Math.abs(world.movingDot[axis]) > WORLD_RADIUS - 4) {
        world.movingDot[axis] = Math.sign(world.movingDot[axis]) *
          (WORLD_RADIUS - 4)
        world.movingDotVel[axis] *= -1
      }
    }
    world.movingDot[1] = clamp(world.movingDot[1],
      terrainHeight(world.movingDot[0], world.movingDot[2]) + 0.4,
      terrainHeight(world.movingDot[0], world.movingDot[2]) + 4.0)
  }
  if (world.landed) {
    world.wingSpeed = 0.06
    world.vel = [0, 0, 0]
    world.pendingCorrection = [0, 0]
    world.pendingCorrectionTicks = 0
    world.impulseVel = [0, 0]
    if (world.time >= world.takeoffAt) {
      world.landed = false
      world.landedKind = ''
      world.vySmooth = 0.9
      world.turnRate = 1.0
    }
    world.state = world.landedKind === 'sugar' ? 'FEEDING' : 'LANDED'
    return world.state
  }
  let turn = commands.turn * 1.9
  if (Math.hypot(world.pos[0], world.pos[2]) > WORLD_RADIUS - 4) {
    const home = Math.atan2(-world.pos[0], world.pos[2])
    turn += wrapAngle(home - world.heading) * 1.0
  }
  const desired = clamp(turn, -2.2, 2.2)
  const limited = world.turnRate +
    clamp(desired - world.turnRate, -7 * dt, 7 * dt)
  world.turnRate += (limited - world.turnRate) *
    Math.min(1.0, 1 - Math.exp(-7 * dt) + 0.35)
  turn = world.turnRate
  world.heading = Math.atan2(
    Math.sin(world.heading + turn * dt),
    Math.cos(world.heading + turn * dt))
  let speedT = 0.7 + commands.thrust * 2.2 + commands.escape * 2.2
  const bitterDominant = (sensory.taste_bitter ?? 0) > 0.4 &&
    (sensory.taste_bitter ?? 0) >= (sensory.taste_sweet ?? 0)
  if ((sensory.taste_sweet ?? 0) > 0.35 &&
      (sensory.taste_bitter ?? 0) < 0.4) {
    speedT *= 0.55
  }
  world.speedSmooth += (clamp(speedT, 0.45, 4.4) - world.speedSmooth) *
    (1 - Math.exp(-5 * dt))
  const speed = world.speedSmooth
  const groundY = terrainHeight(world.pos[0], world.pos[2])
  const cruiseY = groundY + 1.7
  let vy = commands.climb * 1.2 +
    clamp((cruiseY - world.pos[1]) * 0.8, -0.9, 0.9)
  if (sensory.odor > 0.55 && !bitterDominant) vy = Math.min(vy, -0.35)
  if (bitterDominant) vy = Math.max(vy, 0.5)
  const clearance = world.pos[1] - groundY
  if (clearance < 0.85 && sensory.odor <= 0.55) {
    vy = Math.max(vy, clamp((0.85 - clearance) * 2.4, 0.35, 1.25))
  }
  world.vySmooth += (clamp(vy, -1.15, 1.7) - world.vySmooth) *
    (1 - Math.exp(-6 * dt))
  vy = world.vySmooth
  const fx = Math.sin(world.heading), fz = -Math.cos(world.heading)
  world.vel = [fx * speed + world.impulseVel[0], vy,
    fz * speed + world.impulseVel[1]]
  const travel = Math.hypot(world.vel[0], world.vel[1], world.vel[2]) * dt
  const substeps = Math.max(1, Math.ceil(travel / COLLISION_SUBSTEP_M))
  const sdt = dt / substeps
  let correctionBudget = COLLISION_MAX_CORRECTION_M
  for (let s = 0; s < substeps; s++) {
    world.pos = [
      world.pos[0] + world.vel[0] * sdt,
      world.pos[1] + vy * sdt,
      world.pos[2] + world.vel[2] * sdt,
    ]
    const newGround = terrainHeight(world.pos[0], world.pos[2])
    world.pos[1] = clamp(world.pos[1], newGround + 0.38, newGround + 7)
    for (const o of world.obstacles) {
      const dx = world.pos[0] - o.pos[0]
      const dz = world.pos[2] - o.pos[2]
      const dh = Math.hypot(dx, dz)
      const boundary = o.radius + 0.18
      if (dh < boundary && world.pos[1] < o.pos[1] + o.height) {
        const nx = dh > 0.001 ? dx / dh : -fx
        const nz = dh > 0.001 ? dz / dh : -fz
        const push = boundary - dh
        const applied = Math.min(push, correctionBudget)
        correctionBudget -= applied
        world.pos[0] += nx * applied
        world.pos[2] += nz * applied
        if (world.privateCollisionCooldown <= 0) {
          world.collisions += 1
          world.privateCollisionCooldown = 1.2
        }
        if (push > applied) {
          world.pendingCorrection[0] += nx * (push - applied)
          world.pendingCorrection[1] += nz * (push - applied)
          world.pendingCorrectionTicks = COLLISION_CORRECTION_TICKS
        }
        const impulseAlong = world.impulseVel[0] * nx +
          world.impulseVel[1] * nz
        const impulseTarget = Math.min(
          COLLISION_IMPULSE_MAX, COLLISION_IMPULSE_GAIN * push)
        if (impulseAlong < impulseTarget) {
          const kick = impulseTarget - impulseAlong
          world.impulseVel[0] += nx * kick
          world.impulseVel[1] += nz * kick
        }
      }
    }
  }
  const impulseDecay = Math.exp(-dt / COLLISION_IMPULSE_TAU_S)
  world.impulseVel = [world.impulseVel[0] * impulseDecay,
    world.impulseVel[1] * impulseDecay]
  if (world.pendingCorrectionTicks > 0) {
    const step: [number, number] = [
      world.pendingCorrection[0] / world.pendingCorrectionTicks,
      world.pendingCorrection[1] / world.pendingCorrectionTicks,
    ]
    const stepLen = Math.hypot(step[0], step[1])
    const cap = Math.min(COLLISION_MAX_CORRECTION_M, correctionBudget)
    if (stepLen > cap) {
      const f = cap > 0 ? cap / stepLen : 0
      step[0] *= f; step[1] *= f
    }
    world.pos[0] += step[0]
    world.pos[2] += step[1]
    world.pendingCorrection[0] -= step[0]
    world.pendingCorrection[1] -= step[1]
    world.pendingCorrectionTicks -= 1
    if (world.pendingCorrectionTicks === 0) {
      world.pendingCorrection = [0, 0]
    }
  }
  for (const f of world.foods) {
    if (f.kind === 'bitter') continue
    if (dist3(world.pos, f.pos) < 0.55 &&
        (sensory.taste_sweet ?? 0) > 0.35 && !bitterDominant) {
      world.landed = true
      world.landedKind = 'sugar'
      world.takeoffAt = world.time + 3.0
      world.state = 'FEEDING'
      return world.state
    }
  }
  const att = 1 - Math.exp(-6 * dt)
  world.pitch += (clamp(-vy * 0.24 - (speed - 1.6) * 0.04, -0.42, 0.42) -
    world.pitch) * att
  world.roll += (clamp(-turn * 0.26, -0.6, 0.6) - world.roll) * att
  world.wingSpeed = clamp(
    0.45 + speed * 0.22 + commands.escape * 0.5, 0.3, 1.6)
  const proxMax = Math.max(
    sensory.vision_left, sensory.vision_center, sensory.vision_right)
  if (sensory.looming > 0.32 && commands.escape > 0.18) {
    world.state = 'EVADING'
  } else if (bitterDominant) {
    world.state = 'AVOIDING'
  } else if (proxMax > 0.52) {
    world.state = 'AVOIDING'
  } else if (sensory.odor > 0.12) {
    world.state = 'FORAGING'
  } else {
    world.state = 'CRUISING'
  }
  return world.state
}

/* ---------------- client challenges (seeded, measured) ---------------- */

export type ClientChallengeId = 'predator' | 'food' | 'conflict' | 'chase'

export interface ChallengeSetup {
  world: WorldState
  timeoutS: number
  /** Threat spawn time (s) for predator, else null. Conflict and
   *  chase stimuli are live from tick 0, as in flybrain/missions.py. */
  threatAtS: number | null
  objective: string
}

let challengeFoodId = 9000

/**
 * Client challenge worlds, coordinated with flybrain/missions.py:
 * conflict/chase/food use the backend mission layouts and scoring
 * semantics verbatim (sugar+predator simultaneously, measured
 * escape-vs-feed choice; scented moving dot, catch <0.9 m), so a
 * worker run and a backend run are the same trial. Obstacles are
 * cleared as the backend mission worlds clear them. The seed is
 * recorded for replay; layouts are fixed like the backend's.
 */
export function setupChallenge(
  id: ClientChallengeId, seed: number,
  _obstacles: Obstacle[],
): ChallengeSetup {
  void seed
  const world = createWorld([], [], [0, 1.6, 6], 0)
  const place = (kind: 'sugar' | 'bitter', x: number, z: number): Food => ({
    id: challengeFoodId++,
    pos: [x, terrainHeight(x, z) + 0.32, z], kind,
  })
  switch (id) {
    case 'predator':
      return {
        world, timeoutS: 12, threatAtS: 1.5,
        objective: 'Looming threat spawns ahead at t=1.5s — escape ' +
          'success = peak escape command ≥0.5 and ≥2.5 m displacement ' +
          'within the trial.',
      }
    case 'food':
      world.foods = [place('sugar', -1.0, 0.0)]
      return {
        world, timeoutS: 35, threatAtS: null,
        objective: 'Find the sugar by smell, land and feed before ' +
          'the timer ends (backend forage layout).',
      }
    case 'conflict':
      world.foods = [place('sugar', -0.8, 2.5)]
      world.threat = [0.0, 1.95, 4.3]
      world.threatUntil = 999.0
      return {
        world, timeoutS: 15, threatAtS: null,
        objective: 'Sugar and a looming predator at the same time. ' +
          'Measured choice: escape (success) or feed (food beat ' +
          'predator) — neither is scripted.',
      }
    case 'chase':
      world.movingDot = [-1.5, 1.7, 2.5]
      world.movingDotVel = [0.4, 0.0, 0.0]
      world.movingDotTurn = 0.5
      return {
        world, timeoutS: 25, threatAtS: null,
        objective: 'Chase the moving dot (vision + scented-lure ' +
          'odor, modelled): get within 0.9 m before the timer ends.',
      }
  }
}

export interface ChallengeMetrics {
  elapsedS: number
  minSugarDist: number
  minBitterDist: number
  minDotDist: number
  peakEscape: number
  peakFeeding: number
  displacement: number
  displacementAfterThreat: number
  landedSugar: boolean
  collisions: number
  choice: 'escape' | 'feed' | null
}

export function newChallengeMetrics(): ChallengeMetrics {
  return {
    elapsedS: 0, minSugarDist: Infinity, minBitterDist: Infinity,
    minDotDist: Infinity, peakEscape: 0, peakFeeding: 0,
    displacement: 0, displacementAfterThreat: 0,
    landedSugar: false, collisions: 0, choice: null,
  }
}

/** Success is a measured outcome, never assumed. Returns null while
 *  the challenge is still undecided. Conflict mirrors the backend:
 *  escape credited on escape command >0.18 + displacement >1.2 m;
 *  feed on landing / feeding >0.65 — whichever crosses first is
 *  the logged choice (feed = failure, food beat predator). */
export function challengeOutcome(
  id: ClientChallengeId, m: ChallengeMetrics, timeoutS: number,
): { success: boolean; reason: string } | null {
  const timedOut = m.elapsedS >= timeoutS
  switch (id) {
    case 'predator':
      if (m.peakEscape >= 0.5 && m.displacementAfterThreat >= 2.5) {
        return { success: true, reason:
          `escaped: peak escape ${m.peakEscape.toFixed(2)}, ` +
          `${m.displacementAfterThreat.toFixed(1)} m displacement` }
      }
      return timedOut ? { success: false, reason:
        `no full escape: peak escape ${m.peakEscape.toFixed(2)}, ` +
        `${m.displacementAfterThreat.toFixed(1)} m displacement` } : null
    case 'food':
      if (m.landedSugar) {
        return { success: true, reason:
          `landed on sugar at t=${m.elapsedS.toFixed(1)}s` }
      }
      return timedOut ? { success: false, reason:
        `timeout: closest approach ${m.minSugarDist.toFixed(2)} m` } : null
    case 'conflict':
      if (m.choice === 'escape') {
        return { success: true, reason:
          `CHOSE ESCAPE at ${m.elapsedS.toFixed(1)}s: peak escape ` +
          `${m.peakEscape.toFixed(2)}, displacement ` +
          `${m.displacement.toFixed(1)} m, peak feeding ` +
          `${m.peakFeeding.toFixed(2)} — predator beat food` }
      }
      if (m.choice === 'feed') {
        return { success: false, reason:
          `CHOSE FEED at ${m.elapsedS.toFixed(1)}s despite the ` +
          `predator: peak feeding ${m.peakFeeding.toFixed(2)}, ` +
          `peak escape ${m.peakEscape.toFixed(2)} — food beat ` +
          'predator (measured, not scripted)' }
      }
      return timedOut ? { success: false, reason:
        `timeout, no choice crossed: peak escape ` +
        `${m.peakEscape.toFixed(2)}, peak feeding ` +
        `${m.peakFeeding.toFixed(2)}, sugar closest ` +
        `${m.minSugarDist.toFixed(2)} m` } : null
    case 'chase':
      if (m.minDotDist < 0.9) {
        return { success: true, reason:
          `caught the moving dot at ${m.elapsedS.toFixed(1)}s ` +
          `(closest ${m.minDotDist.toFixed(2)} m)` }
      }
      return timedOut ? { success: false, reason:
        `timeout: closest dot approach ${m.minDotDist.toFixed(2)} m` }
        : null
  }
}

/**
 * One running client challenge: stimulus timing (predator spawn)
 * + measured metrics + outcome. Shared verbatim by the live driver
 * (main-thread body, worker brain) and the bench worker (pure vs
 * interface comparison), so both score identically.
 */
export class ChallengeRun {
  readonly id: ClientChallengeId
  readonly seed: number
  readonly setup: ChallengeSetup
  readonly metrics = newChallengeMetrics()
  private threatSpawned = false
  private threatSpawnPos: Vec3 | null = null
  private startPos: Vec3
  outcome: { success: boolean; reason: string } | null = null

  constructor(id: ClientChallengeId, seed: number, obstacles: Obstacle[]) {
    this.id = id
    this.seed = seed
    this.setup = setupChallenge(id, seed, obstacles)
    this.startPos = [...this.setup.world.pos] as Vec3
    this.preTick(0)
  }

  get world(): WorldState { return this.setup.world }
  get timeoutS(): number { return this.setup.timeoutS }

  /** Predator spawn ahead of the fly at the scheduled time. */
  preTick(elapsedS: number): void {
    const world = this.world
    const threatAt = this.setup.threatAtS
    if (threatAt !== null && !this.threatSpawned &&
        elapsedS >= threatAt) {
      this.threatSpawned = true
      this.threatSpawnPos = [...world.pos] as Vec3
      world.threat = [
        world.pos[0] + Math.sin(world.heading) * 2.2,
        world.pos[1] + 0.4,
        world.pos[2] - Math.cos(world.heading) * 2.2,
      ]
      world.threatUntil = world.time + 3.2
    }
  }

  /** Fold one completed tick into the metrics; returns the outcome
   *  once decided (success or timeout), else null. */
  postTick(
    elapsedS: number, commands: { escape: number },
    sensory?: { feeding?: number },
  ): { success: boolean; reason: string } | null {
    const world = this.world
    const m = this.metrics
    m.elapsedS = elapsedS
    m.peakEscape = Math.max(m.peakEscape, commands.escape)
    m.peakFeeding = Math.max(m.peakFeeding, sensory?.feeding ?? 0)
    m.collisions = world.collisions
    m.displacement = dist3(world.pos, this.startPos)
    if (world.landed && world.landedKind === 'sugar') {
      m.landedSugar = true
    }
    for (const f of world.foods) {
      const d = dist3(world.pos, f.pos)
      if (f.kind === 'bitter') {
        m.minBitterDist = Math.min(m.minBitterDist, d)
      } else {
        m.minSugarDist = Math.min(m.minSugarDist, d)
      }
    }
    if (world.movingDot) {
      m.minDotDist = Math.min(
        m.minDotDist, dist3(world.pos, world.movingDot))
    }
    if (this.threatSpawnPos) {
      m.displacementAfterThreat = Math.max(
        m.displacementAfterThreat,
        dist3(world.pos, this.threatSpawnPos))
    }
    if (this.id === 'conflict' && m.choice === null) {
      const escaping = commands.escape > 0.18 && m.displacement > 1.2
      const feeding = m.landedSugar || (sensory?.feeding ?? 0) > 0.65
      if (escaping && feeding) {
        m.choice = m.peakEscape >= m.peakFeeding ? 'escape' : 'feed'
      } else if (escaping) m.choice = 'escape'
      else if (feeding) m.choice = 'feed'
    }
    if (!this.outcome) {
      this.outcome = challengeOutcome(this.id, m, this.timeoutS)
    }
    return this.outcome
  }
}
