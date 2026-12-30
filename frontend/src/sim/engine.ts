/**
 * Fly-LLM-Brain simulation core — pure, headless-testable.
 *
 * Honest scope: browser fallback only. This reflex + neuroevolutionary
 * hybrid runs on a synthetic outdoor world when the Python connectome
 * backend is unreachable or the user picks Browser fallback. It is NOT
 * the connectome, NOT a trained biological model, and there is no LLM
 * feed here — the panel shows "LLM offline". The MLP policy is genuinely
 * evolved in-browser (population
 * evaluated in headless rollouts of this same step function); fixed reflex
 * pathways (looming escape, obstacle bank, landing) override it, mirroring
 * how descending-neuron reflexes dominate in the real animal.
 */

export type Vec3 = [number, number, number]
export type FlightState = 'CRUISING' | 'AVOIDING' | 'FORAGING' | 'EVADING' | 'LANDED'
export type ObstacleKind = 'rock' | 'post' | 'bush' | 'tree' | 'branch' | 'flower'

export interface Obstacle { id: number; pos: Vec3; radius: number; height: number; kind: ObstacleKind }
export interface Food { id: number; pos: Vec3; kind?: 'sugar' | 'bitter' }
export interface Sensory {
  vision_left: number; vision_center: number; vision_right: number
  looming: number; odor_left: number; odor_right: number; odor: number
  ground: number; light: number
  /** Backend gustatory channels (modelled); absent in browser fallback. */
  taste_sweet?: number; taste_bitter?: number; feeding?: number
  /** raw ray distances (m) for the 7 compound-eye rays, left→right */
  ray_distances: number[]
}
export interface Motor {
  left_turn: number; right_turn: number; thrust: number
  escape: number; climb: number; dive: number; pitch: number
}
export interface Env { obstacles: Obstacle[]; foods: Food[]; threat: Vec3 | null; lightOn: boolean }

export const WORLD_RADIUS = 30
export const WIND: Vec3 = [0.55, 0, 0.22] // gentle breeze, +x/+z (m/s, plume drift)
export const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v))
export const dist3 = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

/** Deterministic RNG so episodes/tests are reproducible. */
export function mulberry32(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Rolling meadow height; flattened near the centre so the start area is calm. */
export function terrainHeight(x: number, z: number): number {
  const r = Math.hypot(x, z)
  const amp = clamp((r - 6) / 14) // 0 in centre → 1 out in the hills
  return amp * (0.9 * Math.sin(x * 0.14) * Math.cos(z * 0.11)
    + 0.55 * Math.sin(x * 0.05 + 1.7) * Math.sin(z * 0.07 + 0.4)
    + 0.25 * Math.sin((x + z) * 0.23))
}

const fwdOf = (h: number): Vec3 => [Math.sin(h), 0, -Math.cos(h)]
const rightOf = (h: number): Vec3 => [Math.cos(h), 0, Math.sin(h)]
export const headingTo = (from: Vec3, to: Vec3) => Math.atan2(to[0] - from[0], -(to[2] - from[2]))
export function angleDiff(a: number, b: number) {
  let d = a - b
  while (d > Math.PI) d -= 2 * Math.PI
  while (d < -Math.PI) d += 2 * Math.PI
  return d
}

/**
 * Compound-eye vision: 7 analytic rays (analytic ray-vs-vertical-cylinder,
 * never raycasting InstancedMesh — that is O(rays×instances) per frame).
 * Returns hit distance per ray (Infinity = clear) plus grouped proximity.
 */
export const RAY_OFFSETS = [-1.15, -0.6, -0.22, 0, 0.22, 0.6, 1.15] // radians L→R
export const RAY_RANGE = 5
export function castVisionRays(pos: Vec3, heading: number, obstacles: Obstacle[]): number[] {
  return RAY_OFFSETS.map(off => {
    const dir = fwdOf(heading + off)
    let best = Infinity
    for (const o of obstacles) {
      const ox = o.pos[0] - pos[0], oz = o.pos[2] - pos[2]
      const tca = ox * dir[0] + oz * dir[2]
      if (tca < 0) continue
      const d2 = ox * ox + oz * oz - tca * tca
      const r = o.radius + 0.15
      if (d2 > r * r) continue
      const t = tca - Math.sqrt(r * r - d2)
      if (t < 0 || t > RAY_RANGE) continue
      // vertical extent check at the hit point (rays slope slightly down)
      const hitY = pos[1] - t * 0.06
      const top = o.pos[1] + o.height
      if (hitY > top + 0.1) continue
      if (t < best) best = t
    }
    return best
  })
}
const prox = (d: number) => (Number.isFinite(d) ? clamp(1 - d / RAY_RANGE) : 0)

/** Bilateral antennae odor: inverse-square falloff, plume stretched downwind. */
export function odorAt(point: Vec3, foods: Food[]): number {
  let c = 0
  for (const f of foods) {
    const dx = point[0] - f.pos[0], dy = point[1] - f.pos[1], dz = point[2] - f.pos[2]
    // downwind stretch: points downwind of the source smell it from farther
    const along = dx * WIND[0] + dz * WIND[2]
    const stretch = along > 0 ? 0.45 : 1.25
    const d2 = (dx * dx + dz * dz) * stretch + dy * dy * 2.2
    c += 1 / (1 + d2 / 6.5)
  }
  return clamp(c)
}

export function sense(pos: Vec3, heading: number, env: Env): Sensory {
  const rays = castVisionRays(pos, heading, env.obstacles)
  const right = rightOf(heading)
  const antL: Vec3 = [pos[0] - right[0] * 0.22, pos[1], pos[2] - right[2] * 0.22]
  const antR: Vec3 = [pos[0] + right[0] * 0.22, pos[1], pos[2] + right[2] * 0.22]
  const odor_left = odorAt(antL, env.foods)
  const odor_right = odorAt(antR, env.foods)
  let looming = 0
  if (env.threat) looming = clamp((4.2 - dist3(pos, env.threat)) / 4.2)
  const ground = clamp(1 - (pos[1] - terrainHeight(pos[0], pos[2])) / 2.2)
  return {
    vision_left: Math.max(prox(rays[0]), prox(rays[1]), prox(rays[2]) * 0.8),
    vision_center: Math.max(prox(rays[2]), prox(rays[3]), prox(rays[4])),
    vision_right: Math.max(prox(rays[6]), prox(rays[5]), prox(rays[4]) * 0.8),
    looming, odor_left, odor_right,
    odor: Math.max(odor_left, odor_right),
    ground, light: env.lightOn ? 0.85 : 0.15,
    ray_distances: rays,
  }
}

/* ---------------- neuroevolutionary MLP policy ---------------- */
export const POLICY_IN = 8, POLICY_HIDDEN = 10, POLICY_OUT = 4
export const GENOME_LEN = POLICY_IN * POLICY_HIDDEN + POLICY_HIDDEN + POLICY_HIDDEN * POLICY_OUT + POLICY_OUT
export type Genome = Float32Array

/** Sensible seeded genome: small deterministic weights + thrust bias, so
 *  generation 0 already flies; evolution then tunes it measurably. */
export function seedGenome(seed = 7): Genome {
  const rng = mulberry32(seed)
  const g = new Float32Array(GENOME_LEN)
  for (let i = 0; i < GENOME_LEN; i++) g[i] = (rng() - 0.5) * 0.7
  // hand-wire a few known-good paths: odor diff → turn, vision → turn away
  const W = (i: number, h: number) => i * POLICY_HIDDEN + h
  const V = (h: number, o: number) => POLICY_IN * POLICY_HIDDEN + POLICY_HIDDEN + h * POLICY_OUT + o
  g[W(0, 0)] = -1.4; g[V(0, 0)] = 1.2   // vision_left → turn right (output0 = signed turn)
  g[W(2, 1)] = 1.4; g[V(1, 0)] = 1.2    // vision_right → turn left
  g[W(4, 2)] = -1.2; g[V(2, 0)] = 1.0   // odor_left → turn left
  g[W(5, 3)] = 1.2; g[V(3, 0)] = 1.0    // odor_right → turn right
  g[GENOME_LEN - 2] = 0.9                // thrust bias
  return g
}

export interface PolicyOut { turn: number; pitch: number; thrust: number; escapeBias: number }
export function policyForward(g: Genome, s: Sensory): PolicyOut {
  const x = [s.vision_left, s.vision_center, s.vision_right, s.looming,
    s.odor_left, s.odor_right, s.ground, s.light - 0.5]
  const h = new Float32Array(POLICY_HIDDEN)
  for (let j = 0; j < POLICY_HIDDEN; j++) {
    let a = g[POLICY_IN * POLICY_HIDDEN + j]
    for (let i = 0; i < POLICY_IN; i++) a += x[i] * g[i * POLICY_HIDDEN + j]
    h[j] = Math.tanh(a)
  }
  const o = [0, 0, 0, 0]
  const base = POLICY_IN * POLICY_HIDDEN + POLICY_HIDDEN
  for (let k = 0; k < POLICY_OUT; k++) {
    let a = g[base + POLICY_HIDDEN * POLICY_OUT + k]
    for (let j = 0; j < POLICY_HIDDEN; j++) a += h[j] * g[base + j * POLICY_OUT + k]
    o[k] = Math.tanh(a)
  }
  return { turn: o[0], pitch: o[1], thrust: clamp(0.5 + o[2] * 0.5), escapeBias: clamp(o[3]) }
}

export function mutate(g: Genome, rng: () => number, rate = 0.12, scale = 0.35): Genome {
  const out = new Float32Array(g)
  for (let i = 0; i < out.length; i++) {
    if (rng() < rate) out[i] += (rng() + rng() + rng() - 1.5) * scale
  }
  return out
}
export function crossover(a: Genome, b: Genome, rng: () => number): Genome {
  const out = new Float32Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = rng() < 0.5 ? a[i] : b[i]
  return out
}

/* ---------------- simulation state & step ---------------- */
export interface SimState {
  pos: Vec3; vel: Vec3; heading: number; pitch: number; roll: number
  wing_speed: number; time: number; state: FlightState
  landed: boolean; feedUntil: number; takeoffAt: number
  reward: number; collisions: number; landedCount: number
  saccadeAt: number; saccadeTurn: number; castPhase: number
  turnRate: number; speedSmooth: number; vySmooth: number
  collisionCooldown: number; prevFoodDist: number; progressWindow: number
  windowStart: Vec3; windowTime: number; rng: () => number
  sensory: Sensory; motor: Motor; lastEvent: string
}

export function createSim(seed = 11, start: Vec3 = [0, 1.6, 6]): SimState {
  const rng = mulberry32(seed)
  return {
    pos: [...start] as Vec3, vel: [0, 0, -1], heading: 0.3, pitch: 0, roll: 0,
    wing_speed: 1, time: 0, state: 'CRUISING',
    landed: false, feedUntil: 0, takeoffAt: 0,
    reward: 0, collisions: 0, landedCount: 0,
    saccadeAt: 1 + rng() * 1.5, saccadeTurn: 0, castPhase: rng() * 6.28,
    turnRate: 0, speedSmooth: 1.6, vySmooth: 0,
    collisionCooldown: 0, prevFoodDist: Infinity, progressWindow: 0,
    windowStart: [...start] as Vec3, windowTime: 0, rng,
    sensory: sense(start, 0.3, { obstacles: [], foods: [], threat: null, lightOn: true }),
    motor: { left_turn: 0, right_turn: 0, thrust: 0.5, escape: 0, climb: 0, dive: 0, pitch: 0 },
    lastEvent: '',
  }
}

function nearestFood(pos: Vec3, foods: Food[]): { food: Food; d: number } | null {
  let best: { food: Food; d: number } | null = null
  for (const f of foods) {
    const d = dist3(pos, f.pos)
    if (!best || d < best.d) best = { food: f, d }
  }
  return best
}

/**
 * One fixed step. Reward shaping (per spec, dense progress term so evolution
 * is not starved by the sparse +10):
 *   +1.0/s max for closing on food, +10 landing, −5 collision,
 *   −0.1 per second of low net progress (circling).
 */
export type ControlMode = 'connectome_rate' | 'connectome_spiking' | 'evolved_mlp' | 'reflex_baseline'
/** Browser-local steering modes. Connectome modes are server-side only;
 *  stepSim implements evolved_mlp (policy only, NO reflex overrides),
 *  reflex_baseline (hand rules only, policy ignored) and the legacy
 *  hybrid (default, used by training rollouts). */
export type LocalControlMode = 'hybrid' | 'evolved_mlp' | 'reflex_baseline'

/** Modes the browser owns outright: the local engine steers even when
 *  the backend is connected, and backend telemetry must never
 *  overwrite the local pose/sensors/motors (Fix 1 — these modes used
 *  to flatline at zero because the local engine stood down for a
 *  backend that was not steering them). */
export const isBrowserOwnedMode = (m: ControlMode): boolean =>
  m === 'reflex_baseline' || m === 'evolved_mlp'

/**
 * Predator swoop: exponential approach of the current threat position
 * toward its target. Frame-rate independent and interruptible (a new
 * spawn just retargets). The sensory env must use the CURRENT swoop
 * position returned here — the same point the mesh renders — so
 * looming rises as the visible threat closes, never from an
 * invisible target ahead of the mesh.
 */
export function swoopThreat(from: Vec3, target: Vec3, dt: number): Vec3 {
  const k = 1 - Math.exp(-3.4 * Math.max(0, dt))
  return [
    from[0] + (target[0] - from[0]) * k,
    from[1] + (target[1] - from[1]) * k,
    from[2] + (target[2] - from[2]) * k,
  ]
}

export function stepSim(st: SimState, env: Env, genome: Genome, dt: number,
                        mode: LocalControlMode = 'hybrid'): void {
  st.time += dt
  st.collisionCooldown = Math.max(0, st.collisionCooldown - dt)
  const s = sense(st.pos, st.heading, env)
  st.sensory = s
  const pol = mode === 'reflex_baseline'
    ? { turn: 0, pitch: 0, thrust: 0.45, escapeBias: 0 }
    : policyForward(genome, s)
  const nf = nearestFood(st.pos, env.foods)
  const groundY = terrainHeight(st.pos[0], st.pos[2])

  // --- reward: progress toward food ---
  if (nf && !st.landed) {
    if (Number.isFinite(st.prevFoodDist)) {
      const progress = st.prevFoodDist - nf.d
      st.reward += clamp(progress * 2.2, -dt, dt) // ≈ +1/s when closing steadily
    }
    st.prevFoodDist = nf.d
  }
  // --- reward: circling / low progress ---
  st.windowTime += dt
  if (st.windowTime >= 1) {
    const disp = Math.hypot(st.pos[0] - st.windowStart[0], st.pos[2] - st.windowStart[2])
    if (!st.landed && disp < 0.35) st.reward -= 0.1
    st.windowStart = [...st.pos] as Vec3
    st.windowTime = 0
  }

  // --- landed / feeding ---
  if (st.landed) {
    st.state = 'LANDED'
    st.wing_speed = 0.06
    st.vel = [0, 0, 0]
    st.motor = { left_turn: 0, right_turn: 0, thrust: 0, escape: 0, climb: 0, dive: 0, pitch: 0 }
    if (st.time >= st.takeoffAt) {
      st.landed = false
      st.vySmooth = 0.9 // climb out smoothly; +0.35 m y-jump was a teleport
      st.saccadeTurn = 1.1 // ease away from the food patch (no instant flip)
      st.prevFoodDist = Infinity
      st.lastEvent = 'Fed — taking off again'
    }
    return
  }

  // --- behaviour arbitration (reflexes override policy) ---
  let turn = pol.turn * 0.9
  let speed = 1.1 + pol.thrust * 1.7
  let vy = pol.pitch * 0.8
  let escape = 0
  let state: FlightState = 'CRUISING'
  const proxMax = Math.max(s.vision_left, s.vision_center, s.vision_right)

  if (mode !== 'evolved_mlp' && env.threat && s.looming > 0.32) {
    state = 'EVADING'
    escape = clamp(s.looming * 1.35 + pol.escapeBias * 0.2)
    const away = headingTo(env.threat, st.pos)
    turn += angleDiff(away, st.heading) * 2.4
    speed = 3.4 + escape * 2.2
    vy = 1.6
  } else if (mode !== 'evolved_mlp' && proxMax > 0.52) {
    state = 'AVOIDING'
    // bank away from the closest side; climb over low obstacles
    const sideBias = s.vision_left - s.vision_right
    turn += sideBias * 2.8 + (Math.abs(sideBias) < 0.08 ? (st.rng() < 0.5 ? -1.3 : 1.3) : 0)
    vy = 1.35
    speed = Math.max(1.4, speed)
  } else if (mode !== 'evolved_mlp' && nf && s.odor > 0.12) {
    state = 'FORAGING'
    // Odor casting: zigzag crosswind, amplitude shrinks as odor strengthens,
    // steering up-gradient (bilateral difference + direction to source).
    st.castPhase += dt * 2.6
    const toFood = headingTo(st.pos, nf.food.pos)
    const castAmp = 0.85 * (1 - s.odor)
    const desired = toFood + Math.sin(st.castPhase) * castAmp
      + (s.odor_right - s.odor_left) * 1.6
    turn += angleDiff(desired, st.heading) * 1.7
    speed = nf.d < 1.6 ? 0.65 + nf.d * 0.55 : 1.7 + s.odor * 0.8
    const targetY = nf.food.pos[1] + 0.24
    vy = clamp((targetY - st.pos[1]) * 1.8, -1.1, 1.1)
    // landing: close, slow, descending onto the food
    if (nf.d < 0.5 && st.pos[1] - nf.food.pos[1] < 0.45) {
      st.landed = true
      st.landedCount += 1
      st.reward += 10
      // Land in place: snapping xz to the food centre teleported
      // the fly up to 0.5 m in one step.
      st.feedUntil = st.time + 3
      st.takeoffAt = st.time + 3
      st.state = 'LANDED'
      st.lastEvent = `Landed on food (+10) at t=${st.time.toFixed(1)}s`
      return
    }
  } else {
    // CRUISING: saccades (sharp brief turns) + hover/dart speed oscillation
    if (mode !== 'evolved_mlp' && st.time >= st.saccadeAt) {
      st.saccadeTurn = (st.rng() - 0.5) * 2.0
      st.saccadeAt = st.time + 0.9 + st.rng() * 1.8
    }
    st.saccadeTurn *= Math.exp(-3.2 * dt)
    if (mode !== 'evolved_mlp') turn += st.saccadeTurn + Math.sin(st.time * 0.4) * 0.15
    speed *= 0.82 + 0.3 * Math.sin(st.time * 1.3)
    const cruiseY = groundY + 1.7 + Math.sin(st.time * 0.7) * 0.35
    vy += clamp((cruiseY - st.pos[1]) * 1.1, -0.9, 0.9)
    if (mode !== 'evolved_mlp' && nf && s.odor > 0.05) { // weak odor bias
      turn += angleDiff(headingTo(st.pos, nf.food.pos), st.heading) * 0.7
    }
  }

  if (mode === 'evolved_mlp' && nf && nf.d < 0.5 && st.pos[1] - nf.food.pos[1] < 0.45) {
    st.landed = true; st.landedCount += 1; st.reward += 10
    // Land in place (no centre snap -- see above).
    st.feedUntil = st.time + 3; st.takeoffAt = st.time + 3
    st.state = 'LANDED'; st.lastEvent = 'Landed on food (+10) — MLP only'
    return
  }
  // soft world bound: steer home, no walls
  const r = Math.hypot(st.pos[0], st.pos[2])
  if (r > WORLD_RADIUS - 4) {
    turn += angleDiff(headingTo(st.pos, [0, st.pos[1], 0]), st.heading) * 1.4
  }
  // ground avoidance: start climbing well before contact, proportional
  const clearance = st.pos[1] - groundY
  const landingApproach = state === 'FORAGING' && nf !== null && nf.d < 2.2
  if (clearance < 0.85 && !landingApproach) vy = Math.max(vy, clamp((0.85 - clearance) * 2.4, 0.35, 1.25))

  // --- stability: desired commands are rate/accel limited and damped ---
  // (instant turn/velocity/pitch was the visible flipping/jitter)
  const maxTurn = state === 'EVADING' ? 2.5 : state === 'AVOIDING' ? 2.1 : state === 'FORAGING' ? 1.95 : 1.65
  const desiredTurn = clamp(turn, -maxTurn, maxTurn)
  const turnAlpha = 1 - Math.exp(-7 * dt)
  const accelLimited = st.turnRate + clamp(desiredTurn - st.turnRate, -7 * dt, 7 * dt)
  st.turnRate += (accelLimited - st.turnRate) * Math.min(1, turnAlpha + 0.35)
  turn = st.turnRate
  st.heading = Math.atan2(Math.sin(st.heading + turn * dt), Math.cos(st.heading + turn * dt))
  st.speedSmooth += (clamp(speed, 0.45, 4.4) - st.speedSmooth) * (1 - Math.exp(-5 * dt))
  speed = st.speedSmooth
  st.vySmooth += (clamp(vy, -1.15, 1.7) - st.vySmooth) * (1 - Math.exp(-6 * dt))
  vy = st.vySmooth
  const fwd = fwdOf(st.heading)
  st.vel = [fwd[0] * speed, vy, fwd[2] * speed]
  st.pos = [st.pos[0] + st.vel[0] * dt, st.pos[1] + vy * dt, st.pos[2] + st.vel[2] * dt]
  // terrain at the NEW xz (old-xz clamp clipped into rising slopes)
  const newGroundY = terrainHeight(st.pos[0], st.pos[2])
  st.pos[1] = clamp(st.pos[1], newGroundY + 0.38, newGroundY + 7)

  // --- collisions ---
  for (const o of env.obstacles) {
    const dx = st.pos[0] - o.pos[0], dz = st.pos[2] - o.pos[2]
    const dh = Math.hypot(dx, dz)
    const top = o.pos[1] + o.height
    if (dh < o.radius + 0.16 && st.pos[1] < top) {
      const push = (o.radius + 0.18 - dh) || 0.05
      const nx = dh > 0.001 ? dx / dh : 1, nz = dh > 0.001 ? dz / dh : 0
      st.pos[0] += nx * push; st.pos[2] += nz * push
      st.turnRate += (nx * fwd[2] - nz * fwd[0] > 0 ? -0.9 : 0.9) * dt * 3
      if (st.collisionCooldown <= 0) {
        st.collisions += 1
        st.reward -= 5
        st.collisionCooldown = 1.2
        st.lastEvent = `Collision with ${o.kind} (−5)`
      }
    }
  }
  if (st.pos[1] <= newGroundY + 0.39 && vy < -0.55 && st.collisionCooldown <= 0) {
    st.collisions += 1
    st.reward -= 5
    st.collisionCooldown = 1.2
    st.lastEvent = 'Ground strike (−5)'
  }

  st.state = state
  const pitchT = clamp(-vy * 0.24 - (speed - 1.6) * 0.04, -0.42, 0.42)
  const rollT = clamp(-turn * 0.26, -0.6, 0.6) // banked, never near-flip
  const attAlpha = 1 - Math.exp(-6 * dt)
  st.pitch += (pitchT - st.pitch) * attAlpha
  st.roll += (rollT - st.roll) * attAlpha
  st.wing_speed = clamp(0.45 + speed * 0.22 + escape * 0.5, 0.3, 1.6)
  st.motor = {
    left_turn: clamp(-turn / 3.2), right_turn: clamp(turn / 3.2),
    thrust: clamp(speed / 4.6), escape,
    climb: clamp(vy / 1.6), dive: clamp(-vy / 1.6), pitch: st.pitch,
  }
}

/* ---------------- headless training (neuroevolution) ---------------- */
export interface EpisodeResult { fitness: number; landed: boolean; collisions: number }
export function runEpisode(genome: Genome, env: Env, seed: number, seconds = 26): EpisodeResult {
  const rng = mulberry32(seed)
  const start: Vec3 = [(rng() - 0.5) * 10, 1.7, 5 + rng() * 5]
  const st = createSim(seed, start)
  st.heading = rng() * Math.PI * 2
  const dt = 1 / 30
  const steps = Math.floor(seconds / dt)
  for (let i = 0; i < steps; i++) {
    stepSim(st, env, genome, dt)
    if (st.landed) break // episode ends at first landing
  }
  return { fitness: st.reward, landed: st.landedCount > 0, collisions: st.collisions }
}

export interface GenerationResult {
  population: Genome[]; best: Genome; bestFitness: number
  meanFitness: number; successRate: number
}
/** Evaluate a population headlessly, keep elites, breed the rest. */
export function evolveGeneration(pop: Genome[], env: Env, seed: number): GenerationResult {
  const rng = mulberry32(seed)
  const scored = pop.map((g, i) => ({ g, r: runEpisode(g, env, seed * 131 + i * 17 + 5) }))
  scored.sort((a, b) => b.r.fitness - a.r.fitness)
  const bestFitness = scored[0].r.fitness
  const meanFitness = scored.reduce((a, x) => a + x.r.fitness, 0) / scored.length
  const successRate = scored.filter(x => x.r.landed).length / scored.length
  const elites = scored.slice(0, 3).map(x => x.g)
  const next: Genome[] = [...elites]
  while (next.length < pop.length) {
    const pick = () => scored[Math.floor(Math.pow(rng(), 1.7) * scored.length)].g
    const child = rng() < 0.55 ? crossover(pick(), pick(), rng) : new Float32Array(pick())
    next.push(mutate(child, rng))
  }
  return { population: next, best: elites[0], bestFitness, meanFitness, successRate }
}

export function initialPopulation(size = 12, seed = 7): Genome[] {
  const rng = mulberry32(seed * 999 + 1)
  const pop: Genome[] = [seedGenome(seed)]
  while (pop.length < size) pop.push(mutate(seedGenome(seed + pop.length), rng, 0.3, 0.55))
  return pop
}

/* ---------------- camera / placement helpers (pure) ---------------- */
/** Push a point (XZ) at least minDist away from a centre; used so spawned
 *  objects never land on top of the fly/camera. */
export function pushOutXZ(point: Vec3, centre: Vec3, minDist: number): Vec3 {
  const dx = point[0] - centre[0], dz = point[2] - centre[2]
  const d = Math.hypot(dx, dz)
  if (d >= minDist) return [...point] as Vec3
  const nx = d > 0.001 ? dx / d : 1, nz = d > 0.001 ? dz / d : 0
  return [centre[0] + nx * minDist, point[1], centre[2] + nz * minDist]
}

/**
 * Keep the chase camera out of obstacles: walk the fly→camera segment
 * analytically against obstacle cylinders (no raycasting instanced meshes).
 * If blocked, stop before the obstacle; if that would be too close to the
 * fly, lift above it instead. Camera also never goes under the terrain.
 */
export function clearCameraPosition(fly: Vec3, desired: Vec3, obstacles: Obstacle[], minDist = 2.0): Vec3 {
  const dx = desired[0] - fly[0], dy = desired[1] - fly[1], dz = desired[2] - fly[2]
  const len = Math.hypot(dx, dy, dz) || 1
  let tHit = 1
  let hitTop = -Infinity
  for (const o of obstacles) {
    const r = o.radius + 0.35
    const ox = fly[0] - o.pos[0], oz = fly[2] - o.pos[2]
    const a = dx * dx + dz * dz
    if (a < 1e-6) continue
    const b = 2 * (ox * dx + oz * dz)
    const c = ox * ox + oz * oz - r * r
    const disc = b * b - 4 * a * c
    if (disc < 0) continue
    const t = (-b - Math.sqrt(disc)) / (2 * a)
    if (t <= 0.02 || t >= tHit) continue
    const yAt = fly[1] + dy * t
    const top = o.pos[1] + o.height + 0.25
    if (yAt > top) continue
    tHit = t; hitTop = top
  }
  let out: Vec3
  if (tHit < 1) {
    const tStop = Math.max(0, tHit - 0.45 / len)
    if (tStop * len >= minDist) {
      out = [fly[0] + dx * tStop, fly[1] + dy * tStop, fly[2] + dz * tStop]
    } else {
      // too close if we stop: rise over the obstacle, keep some distance
      const t = Math.min(1, minDist / len)
      out = [fly[0] + dx * t, Math.max(fly[1] + dy * t, hitTop + 0.55), fly[2] + dz * t]
    }
  } else {
    out = [...desired] as Vec3
  }
  out[1] = Math.max(out[1], terrainHeight(out[0], out[2]) + 0.6)
  return out
}
