/**
 * Parametric Drosophila morphology + animation math (Phase 4).
 * Pure functions — unit-tested, no Three.js, no allocation in frame loop
 * beyond returned constants computed once at module load.
 *
 * Coordinate convention matches FlyModel: -Z forward (head), +Y up,
 * X lateral. Units are model units; FlyModel root scales 0.62.
 */

export interface AbdomenSegment {
  z: number; y: number; radius: number; squashY: number; stripe: number
}

/** 6 tergite segments tapering to a point, alternating band darkness. */
export const ABDOMEN_SEGMENTS: AbdomenSegment[] = [0, 1, 2, 3, 4, 5].map(i => ({
  z: 0.10 + i * 0.105,
  y: -0.015 + i * 0.012 - Math.max(0, i - 3) * 0.02,
  radius: 0.185 * (1 - i * 0.115),
  squashY: 0.9 - i * 0.035,
  stripe: i % 2,
}))

export interface LegSpec {
  side: -1 | 1
  /** hip attach point */
  hip: [number, number, number]
  /** femur direction/length, tibia direction/length, tarsus length */
  femurLen: number; tibiaLen: number; tarsusLen: number
  /** rest angles: femur lift (rad, + = raised), yaw splay */
  lift: number; yaw: number
  /** tripod gait phase: legs (L1,R2,L3) vs (R1,L2,R3) */
  phase: number
}

const LEG_ROWS: { z: number; yaw: number; femur: number; tibia: number }[] = [
  { z: -0.20, yaw: -0.55, femur: 0.20, tibia: 0.24 }, // front, angled forward
  { z: -0.02, yaw: 0.05, femur: 0.23, tibia: 0.27 },  // mid, longest
  { z: 0.16, yaw: 0.62, femur: 0.22, tibia: 0.28 },   // hind, angled back
]

export const LEGS: LegSpec[] = ([-1, 1] as const).flatMap(side =>
  LEG_ROWS.map((row, i): LegSpec => ({
    side,
    hip: [side * 0.13, -0.10, row.z],
    femurLen: row.femur, tibiaLen: row.tibia, tarsusLen: 0.10,
    lift: 0.55, yaw: side * row.yaw,
    phase: ((side === -1) === (i !== 1)) ? 0 : Math.PI,
  })))

/** Wing outline (x = span 0..0.82, y = chord) — teardrop, rounded tip. */
export const WING_OUTLINE: [number, number][] = [
  [0, 0.02], [0.18, 0.10], [0.42, 0.13], [0.66, 0.10], [0.82, 0.01],
  [0.78, -0.08], [0.55, -0.15], [0.28, -0.15], [0.08, -0.07], [0, -0.02],
]

/** Longitudinal veins + cross-veins as polylines in wing space. */
export const WING_VEINS: [number, number][][] = [
  [[0, 0.02], [0.2, 0.09], [0.45, 0.12], [0.7, 0.08], [0.82, 0.01]], // costa/R1
  [[0.02, 0.0], [0.3, 0.05], [0.58, 0.04], [0.78, -0.03]],           // R2+3
  [[0.02, -0.02], [0.32, 0.0], [0.6, -0.03], [0.72, -0.08]],         // R4+5
  [[0.02, -0.03], [0.3, -0.06], [0.52, -0.11]],                      // M
  [[0.02, -0.04], [0.22, -0.10], [0.38, -0.14]],                     // CuA
  [[0.30, 0.05], [0.31, 0.0]],                                       // r-m cross
  [[0.52, -0.02], [0.51, -0.10]],                                    // dm-cu cross
]

const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

/**
 * Escape flash envelope: sharp attack when escape motor crosses,
 * exponential decay. Pure: caller keeps `level` in a ref.
 */
export function escapeFlashStep(level: number, escape: number, dt: number): number {
  const target = escape > 0.45 ? clamp01((escape - 0.45) / 0.55) : 0
  if (target > level) return Math.min(target, level + dt * 9) // ~110ms attack
  return Math.max(0, level - dt * 2.2) // ~450ms decay
}

/**
 * Extra visual bank from turn rate (rad/s of heading change).
 * The pose quaternion already carries sim roll; this adds the
 * aerodynamic lean a real fly shows entering a turn, capped.
 */
export function bankFromTurnRate(turnRate: number): number {
  return Math.max(-0.5, Math.min(0.5, -turnRate * 0.32))
}

/** Wing flap amplitude/frequency from thrust state; landed = folded rest. */
export function wingKinematics(wingSpeed: number, landed: boolean, blur: number) {
  const amp = (landed ? 0.05 : 0.5 + clamp01(wingSpeed / 1.6) * 0.45) * (1 - blur * 0.92)
  const freq = landed ? 3 : Math.min(52 + wingSpeed * 42, 2 * Math.PI * 7)
  return { amp, freq, restAngle: landed ? 0.08 : 0.28 }
}

/** Halteres oscillate antiphase to wings (gyroscope organs). */
export function haltereAngle(flapPhase: number, wingSpeed: number, landed: boolean): number {
  if (landed) return 0
  return Math.sin(flapPhase + Math.PI) * 0.5 * clamp01(wingSpeed)
}

/** Leg tuck: 0 = walking stance (landed), 1 = streamlined (flight). */
export function legTuck(landed: boolean, speed: number): number {
  return landed ? 0 : clamp01(0.35 + speed * 0.18)
}

/** Grass blade counts per adaptive-DPR tier index (0=lowest DPR). */
export const GRASS_COUNTS = [9000, 16000, 24000] as const
export function grassCountForTier(tier: number): number {
  return GRASS_COUNTS[Math.max(0, Math.min(GRASS_COUNTS.length - 1, tier))]
}
