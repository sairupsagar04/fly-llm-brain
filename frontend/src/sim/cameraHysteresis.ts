import type { Vec3 } from './engine'

/**
 * Camera clearance branch hysteresis (Phase 1).
 *
 * clearCameraPosition() picks one of three branches per frame:
 * 'clear' (desired position is fine), 'stop' (halt before an obstacle)
 * or 'lift' (rise over it because stopping would be too close to the
 * fly). Near a branch boundary the choice can flip every frame, which
 * reads as camera shake even when the fly pose is smooth. This filter
 * holds the current branch until a different branch persists for
 * PERSIST_FRAMES consecutive frames — or the candidate target is far
 * enough from the held target that holding would be plainly wrong
 * (genuine geometry change), in which case it switches immediately.
 * Within a branch the target still updates every frame, so tracking
 * stays smooth; only branch *changes* are debounced.
 */

export type CameraBranch = 'clear' | 'stop' | 'lift'

export const PERSIST_FRAMES = 3
export const IMMEDIATE_SWITCH_M = 2.0

/**
 * Classify which branch clearCameraPosition took, from its inputs and
 * output. Lift is detectable because the output sits well above the
 * desired height; stop because the output is well short of the
 * desired distance from the fly.
 */
export function classifyBranch(fly: Vec3, desired: Vec3, clear: Vec3): CameraBranch {
  if (clear[1] > desired[1] + 0.3) return 'lift'
  const desiredDist = Math.hypot(desired[0] - fly[0], desired[2] - fly[2])
  const clearDist = Math.hypot(clear[0] - fly[0], clear[2] - fly[2])
  if (clearDist < desiredDist - 0.3) return 'stop'
  return 'clear'
}

export class CameraBranchHysteresis {
  private branch: CameraBranch | null = null
  private pending: CameraBranch | null = null
  private pendingFrames = 0
  private held: Vec3 | null = null

  reset(): void {
    this.branch = null
    this.pending = null
    this.pendingFrames = 0
    this.held = null
  }

  get currentBranch(): CameraBranch | null { return this.branch }

  /**
   * Feed this frame's clearance result; returns the target the camera
   * should actually chase this frame.
   */
  update(fly: Vec3, desired: Vec3, clear: Vec3): Vec3 {
    const candidate = classifyBranch(fly, desired, clear)
    if (this.branch === null || this.held === null) {
      this.branch = candidate
      this.held = [...clear] as Vec3
      return this.held
    }
    if (candidate === this.branch) {
      this.pending = null
      this.pendingFrames = 0
      this.held = [...clear] as Vec3
      return this.held
    }
    // Candidate is a different branch. Switch at once if it is far from
    // what we are holding (real geometry change, not boundary flicker).
    const jump = Math.hypot(
      clear[0] - this.held[0], clear[1] - this.held[1], clear[2] - this.held[2])
    if (jump > IMMEDIATE_SWITCH_M) {
      this.branch = candidate
      this.pending = null
      this.pendingFrames = 0
      this.held = [...clear] as Vec3
      return this.held
    }
    if (this.pending === candidate) {
      this.pendingFrames += 1
    } else {
      this.pending = candidate
      this.pendingFrames = 1
    }
    if (this.pendingFrames >= PERSIST_FRAMES) {
      this.branch = candidate
      this.pending = null
      this.pendingFrames = 0
      this.held = [...clear] as Vec3
      return this.held
    }
    // Hold the previous branch target for this frame. Note: the held
    // target is last frame's clearance result, at most PERSIST_FRAMES
    // old, and the camera lerps toward it — no visible freeze.
    return this.held
  }
}

/**
 * Shadow texel snapping (Phase 1, optional/low-risk).
 *
 * A directional shadow camera that follows the fly continuously makes
 * shadow edges crawl/shimmer because the shadow map texel grid slides
 * over the world. Snapping the light rig's centre to whole texels in
 * light space keeps the grid world-locked between texel steps.
 *
 * `lightDir` points from the scene toward the light (normalised).
 * Returns the snapped centre; place the light at centre + lightDir*d
 * and aim it at centre.
 */
export function snapToShadowTexel(
  centre: Vec3, lightDir: Vec3, orthoHalfExtent: number, mapSize: number,
): Vec3 {
  const texel = (2 * orthoHalfExtent) / mapSize
  // Light-space basis: z along lightDir, x/y spanning the shadow plane.
  const z = norm(lightDir)
  const upHint: Vec3 = Math.abs(z[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0]
  const x = norm(cross(upHint, z))
  const y = cross(z, x)
  const lx = dot(centre, x), ly = dot(centre, y), lz = dot(centre, z)
  const sx = Math.round(lx / texel) * texel
  const sy = Math.round(ly / texel) * texel
  // Snap depth too: the centre is then fully texel-quantised, so
  // sub-texel fly movement leaves the whole light rig stationary.
  const sz = Math.round(lz / texel) * texel
  return [
    x[0] * sx + y[0] * sy + z[0] * sz,
    x[1] * sx + y[1] * sy + z[1] * sz,
    x[2] * sx + y[2] * sy + z[2] * sz,
  ]
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
function norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1
  return [a[0] / l, a[1] / l, a[2] / l]
}
