/**
 * Multi-fly social sensing (2027-01-02).
 *
 * A second fly runs the SAME MaleCNS connectome worker (a second
 * RateSim state in the same worker, half tick rate). What is new
 * here is only the *sensing* between the two bodies, and it is
 * modelled interface geometry, labelled as such everywhere it
 * surfaces:
 *  - conspecific odor: a bilateral plume from the other fly
 *    (cuticular-hydrocarbon analogue; strength falls with distance,
 *    side from bearing) added to the odor channels;
 *  - conspecific vision: a small moving-object sector term;
 *  - looming only when the other fly is closing fast and near
 *    (collision-course analogue), capped below predator looming.
 * No social circuit is claimed: the extract has no labelled
 * social/pheromone pathway readout, and steering still splits
 * connectome vs labelled interface term per fly. Odor approach
 * sign remains interface-carried (docs/odor-lateralisation-audit.md).
 */
import type { Vec3 } from './engine'
import type { Channels } from './connectome/rateSim'

export const SOCIAL_KIND =
  'modelled_conspecific_sensing_not_social_circuit'
export const SOCIAL_ODOR_RANGE_M = 6
export const SOCIAL_VISION_RANGE_M = 7
export const SOCIAL_LOOMING_MAX = 0.45
/** Companion brain ticks every N primary ticks (performance guard). */
export const COMPANION_TICK_EVERY = 2
/** Auto-shed companion if worker tick exceeds this sustained. */
export const COMPANION_TICK_BUDGET_MS = 28

const clamp01 = (v: number) => Math.max(0, Math.min(1, v))
const wrapAngle = (d: number) =>
  ((d + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI

export interface SocialStimulus {
  distanceM: number
  /** -1 left .. +1 right bearing of the other fly. */
  side: number
  odorLeft: number
  odorRight: number
  visionLeft: number
  visionCenter: number
  visionRight: number
  looming: number
  /** Closing speed m/s (positive = approaching). */
  closingSpeed: number
  kind: typeof SOCIAL_KIND
}

/** Modelled conspecific stimulus for `self` perceiving `other`. */
export function socialStimulus(
  selfPos: Vec3, selfHeading: number, selfVel: Vec3,
  otherPos: Vec3, otherVel: Vec3,
): SocialStimulus {
  const dx = otherPos[0] - selfPos[0]
  const dy = otherPos[1] - selfPos[1]
  const dz = otherPos[2] - selfPos[2]
  const distanceM = Math.hypot(dx, dy, dz)
  const bearing = Math.atan2(dx, -dz)
  const side = Math.max(-1, Math.min(1,
    wrapAngle(bearing - selfHeading) / 1.2))
  // Closing speed along the line of sight.
  const inv = distanceM > 1e-6 ? 1 / distanceM : 0
  const closingSpeed = -((otherVel[0] - selfVel[0]) * dx +
    (otherVel[1] - selfVel[1]) * dy +
    (otherVel[2] - selfVel[2]) * dz) * inv
  const odor = clamp01(1 - distanceM / SOCIAL_ODOR_RANGE_M) ** 1.5 * 0.7
  const vision = clamp01(1 - distanceM / SOCIAL_VISION_RANGE_M) * 0.35
  const looming = distanceM < 2.2 && closingSpeed > 0.8
    ? clamp01((2.2 - distanceM) / 2.2) *
      clamp01(closingSpeed / 2.5) * SOCIAL_LOOMING_MAX
    : 0
  return {
    distanceM, side, closingSpeed,
    odorLeft: odor * clamp01(-side + 0.5),
    odorRight: odor * clamp01(side + 0.5),
    visionLeft: vision * clamp01(-side + 0.35),
    visionCenter: vision * clamp01(1 - Math.abs(side)),
    visionRight: vision * clamp01(side + 0.35),
    looming,
    kind: SOCIAL_KIND,
  }
}

/** Merge a social stimulus into base channels (max, never sum --
 *  channels stay in [0,1] and food odor is not double-counted). */
export function mergeSocialChannels(
  base: Channels, stim: SocialStimulus,
): Channels {
  const m = (k: string, v: number) =>
    Math.max(base[k] ?? 0, clamp01(v))
  return {
    ...base,
    odor_left: m('odor_left', stim.odorLeft),
    odor_right: m('odor_right', stim.odorRight),
    vision_left: m('vision_left', stim.visionLeft),
    vision_center: m('vision_center', stim.visionCenter),
    vision_right: m('vision_right', stim.visionRight),
    looming: m('looming', stim.looming),
  }
}

/**
 * Performance guard: shed the companion (return false) after
 * `shedAfter` consecutive worker ticks over budget; recover only
 * on explicit re-enable (no oscillation).
 */
export class CompanionGuard {
  private overStreak = 0
  shed = false
  constructor(private shedAfter = 30) {}
  observe(tickMs: number): boolean {
    if (this.shed) return false
    if (tickMs > COMPANION_TICK_BUDGET_MS) {
      this.overStreak += 1
      if (this.overStreak >= this.shedAfter) this.shed = true
    } else {
      this.overStreak = 0
    }
    return !this.shed
  }
  reset(): void { this.overStreak = 0; this.shed = false }
}
