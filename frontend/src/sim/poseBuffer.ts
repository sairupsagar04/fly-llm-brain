import type { Vec3 } from './engine'

/**
 * Timestamped pose interpolation buffer (Phase 1 — kill the shake).
 *
 * The backend ticks at 18 Hz; the display renders at ~60 Hz. Rendering
 * the raw tick pose gives a staircase, and exponentially lerping toward
 * it with a different time constant per channel (the old FlyModel:
 * pos 14/s, heading 10/s, pitch/roll 8/s, camera on the raw pose)
 * gives swimming/shaking attitude. Instead, tick poses are stored with
 * timestamps and the visual pose is sampled INTERP_DELAY_MS in the past,
 * linearly interpolated between the two bracketing ticks. One visual
 * pose, computed once per frame, feeds the fly model, the camera and
 * the sightlines — no competing smoothers.
 *
 * Time base is the client's performance.now() clock. When the backend
 * supplies a server timestamp, App maps it onto the client clock with a
 * fixed offset anchored on the first tick, so tick *spacing* comes from
 * the server (immune to network jitter) while the epoch stays local.
 * Missing seq/timestamp fields degrade to client receive time.
 */

export const INTERP_DELAY_MS = 100
/** How far past the newest tick we may extrapolate before holding. */
export const MAX_EXTRAP_MS = 200
/** A positional jump larger than this between ticks is a reset/teleport. */
export const SNAP_DISTANCE_M = 4
/** A tick gap longer than this (reconnect, long stall) re-anchors. */
export const SNAP_GAP_MS = 1500
const MAX_SAMPLES = 64
const MAX_HEADING_RATE = 6 // rad/s clamp for extrapolation

export interface PoseSample {
  /** Client-clock timestamp in ms (performance.now() domain). */
  tMs: number
  pos: Vec3
  vel: Vec3
  heading: number
  pitch: number
  roll: number
  wingSpeed: number
  seq?: number
}

export type PoseSampleMode = 'interp' | 'extrap' | 'hold' | 'empty'

export interface InterpolatedPose {
  pos: Vec3
  vel: Vec3
  heading: number
  pitch: number
  roll: number
  wingSpeed: number
  quat: Quat
  mode: PoseSampleMode
  /** ms between the render target time and the newest tick (negative = behind). */
  targetAgeMs: number
}

export const wrapAngle = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))

/** Shortest-arc angle interpolation (handles the ±π seam). */
export function lerpAngle(a: number, b: number, t: number): number {
  return a + wrapAngle(b - a) * t
}

export type Quat = [number, number, number, number] // x, y, z, w

/**
 * Orientation as a quaternion: q = qY(heading) · qX(pitch) · qZ(roll),
 * matching the old scene graph (root yaw, body pitch/roll). Slerping
 * quaternions takes the true shortest arc in SO(3) — no Euler seam or
 * channel fighting — which is why the model consumes `quat` while
 * heading/pitch/roll remain for camera/HUD readouts.
 */
export function quatFromPose(heading: number, pitch: number, roll: number): Quat {
  const cy = Math.cos(heading / 2), sy = Math.sin(heading / 2)
  const cx = Math.cos(pitch / 2), sx = Math.sin(pitch / 2)
  const cz = Math.cos(roll / 2), sz = Math.sin(roll / 2)
  // qY * qX
  const ax = cy * sx, ay = sy * cx, az = -sy * sx, aw = cy * cx
  // (qY*qX) * qZ
  return [
    ax * cz + aw * sz,
    ay * cz - ax * sz,
    az * cz + ay * sz,
    aw * cz - az * sz,
  ]
}

/** Shortest-arc quaternion slerp (handles the q ≡ −q double cover). */
export function slerpQuat(a: Quat, b: Quat, t: number): Quat {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
  const bb: Quat = dot < 0 ? [-b[0], -b[1], -b[2], -b[3]] : b
  dot = Math.min(1, Math.abs(dot))
  if (dot > 0.9995) { // near-identical: normalised lerp is exact enough
    const r: Quat = [
      a[0] + (bb[0] - a[0]) * t, a[1] + (bb[1] - a[1]) * t,
      a[2] + (bb[2] - a[2]) * t, a[3] + (bb[3] - a[3]) * t,
    ]
    const l = Math.hypot(...r) || 1
    return [r[0] / l, r[1] / l, r[2] / l, r[3] / l]
  }
  const theta = Math.acos(dot), sinTheta = Math.sin(theta)
  const wa = Math.sin((1 - t) * theta) / sinTheta
  const wb = Math.sin(t * theta) / sinTheta
  return [
    a[0] * wa + bb[0] * wb, a[1] * wa + bb[1] * wb,
    a[2] * wa + bb[2] * wb, a[3] * wa + bb[3] * wb,
  ]
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const dist = (a: Vec3, b: Vec3) =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])

function poseOf(s: PoseSample, mode: PoseSampleMode, targetAgeMs: number): InterpolatedPose {
  return {
    pos: [...s.pos] as Vec3, vel: [...s.vel] as Vec3,
    heading: s.heading, pitch: s.pitch, roll: s.roll,
    wingSpeed: s.wingSpeed,
    quat: quatFromPose(s.heading, s.pitch, s.roll), mode, targetAgeMs,
  }
}

export class PoseBuffer {
  private samples: PoseSample[] = []
  /** Incremented whenever the buffer snaps (reset/teleport/reconnect),
   *  so the camera can re-anchor instantly instead of gliding across. */
  snapCounter = 0
  lastSeq: number | null = null

  get depth(): number { return this.samples.length }
  get newest(): PoseSample | null { return this.samples[this.samples.length - 1] ?? null }

  clear(snap = true): void {
    if (this.samples.length > 0 && snap) this.snapCounter += 1
    this.samples = []
    this.lastSeq = null
  }

  /**
   * Add a tick pose. Returns 'accepted' | 'snapped' | 'stale'.
   * A snap clears history first, so the visual pose jumps straight to
   * the new location instead of gliding across the meadow.
   */
  push(sample: PoseSample): 'accepted' | 'snapped' | 'stale' {
    const prev = this.newest
    if (prev) {
      // Duplicate / out-of-order tick first: never rewind the timeline,
      // and a reordered packet must not look like a teleport/restart.
      if (sample.tMs <= prev.tMs) return 'stale'
      if (sample.seq !== undefined && this.lastSeq !== null && sample.seq <= this.lastSeq) {
        // Small regression = reorder/duplicate → discard. Large
        // regression with time still advancing = backend restart
        // (seq reset to ~0) → snap below.
        if (this.lastSeq - sample.seq <= 5) return 'stale'
      }
      const seqRegressed =
        sample.seq !== undefined && this.lastSeq !== null &&
        this.lastSeq - sample.seq > 5
      const jumped = dist(sample.pos, prev.pos) > SNAP_DISTANCE_M
      const gapped = sample.tMs - prev.tMs > SNAP_GAP_MS
      if (seqRegressed || jumped || gapped) {
        this.clear()
        this.samples.push(sample)
        this.lastSeq = sample.seq ?? null
        return 'snapped'
      }
    }
    this.samples.push(sample)
    if (sample.seq !== undefined) this.lastSeq = sample.seq
    if (this.samples.length > MAX_SAMPLES) {
      this.samples.splice(0, this.samples.length - MAX_SAMPLES)
    }
    return 'accepted'
  }

  /** Drop samples that can no longer bracket any future render target. */
  private prune(targetMs: number): void {
    // Keep the newest sample at-or-before the target (the left bracket)
    // plus everything after it; drop the rest.
    let drop = 0
    while (drop + 1 < this.samples.length && this.samples[drop + 1].tMs <= targetMs) drop += 1
    if (drop > 0) this.samples.splice(0, drop)
  }

  /**
   * Sample the visual pose for a frame rendered at `nowMs`
   * (performance.now() domain), INTERP_DELAY_MS behind real time.
   */
  sampleAt(nowMs: number, delayMs = INTERP_DELAY_MS): InterpolatedPose | null {
    const n = this.samples.length
    if (n === 0) return null
    const newest = this.samples[n - 1]
    // Render-head clamp (clock skew/drift guard): the render target is
    // delayMs behind the client clock and never ahead of
    // newest+MAX_EXTRAP, so a stalled/skewed timeline extrapolates at
    // most MAX_EXTRAP_MS then holds. If mapped tick times run ahead of
    // the client clock, bracketing still works — just with more delay.
    // Empty buffer returned above; a paused backend stops pushing, so
    // the same clamp-then-hold path applies.
    const rawTarget = nowMs - delayMs
    const target = Math.min(rawTarget, newest.tMs + MAX_EXTRAP_MS)
    const targetAgeMs = rawTarget - newest.tMs
    this.prune(target)
    const first = this.samples[0]

    // Render target before the oldest tick (startup): hold the first pose.
    if (target <= first.tMs) return poseOf(first, 'hold', targetAgeMs)

    // Render target past the newest tick (tick stall): extrapolate with
    // the last velocity / heading rate, clamped to MAX_EXTRAP_MS, then
    // hold — the fly must never run away on a dead connection.
    if (target >= newest.tMs) {
      const aheadMs = Math.min(target - newest.tMs, MAX_EXTRAP_MS)
      const aheadS = aheadMs / 1000
      let headingRate = 0
      if (this.samples.length >= 2) {
        const prev = this.samples[this.samples.length - 2]
        const dtS = (newest.tMs - prev.tMs) / 1000
        if (dtS > 0.001) {
          headingRate = Math.max(-MAX_HEADING_RATE,
            Math.min(MAX_HEADING_RATE, wrapAngle(newest.heading - prev.heading) / dtS))
        }
      }
      const held = rawTarget - newest.tMs > MAX_EXTRAP_MS
      return {
        pos: [
          newest.pos[0] + newest.vel[0] * aheadS,
          newest.pos[1] + newest.vel[1] * aheadS,
          newest.pos[2] + newest.vel[2] * aheadS,
        ],
        vel: [...newest.vel] as Vec3,
        heading: newest.heading + headingRate * aheadS,
        pitch: newest.pitch, roll: newest.roll,
        wingSpeed: newest.wingSpeed,
        quat: quatFromPose(newest.heading + headingRate * aheadS, newest.pitch, newest.roll),
        mode: held ? 'hold' : 'extrap',
        targetAgeMs,
      }
    }

    // Normal path: interpolate between the bracketing ticks.
    for (let i = 0; i + 1 < this.samples.length; i++) {
      const a = this.samples[i], b = this.samples[i + 1]
      if (target >= a.tMs && target < b.tMs) {
        const t = (target - a.tMs) / (b.tMs - a.tMs)
        return {
          pos: [lerp(a.pos[0], b.pos[0], t), lerp(a.pos[1], b.pos[1], t), lerp(a.pos[2], b.pos[2], t)],
          vel: [lerp(a.vel[0], b.vel[0], t), lerp(a.vel[1], b.vel[1], t), lerp(a.vel[2], b.vel[2], t)],
          heading: lerpAngle(a.heading, b.heading, t),
          pitch: lerpAngle(a.pitch, b.pitch, t),
          roll: lerpAngle(a.roll, b.roll, t),
          wingSpeed: lerp(a.wingSpeed, b.wingSpeed, t),
          quat: slerpQuat(
            quatFromPose(a.heading, a.pitch, a.roll),
            quatFromPose(b.heading, b.pitch, b.roll), t),
          mode: 'interp',
          targetAgeMs,
        }
      }
    }
    // Unreachable given the guards above; hold newest rather than crash.
    return poseOf(newest, 'hold', targetAgeMs)
  }
}

/**
 * Maps server timestamps onto the client performance.now() clock.
 * Anchored on the first tick (offset = receive − server); re-anchors
 * if the mapped time drifts implausibly from receive time (server
 * restart, clock step), so spacing stays server-true in steady state.
 */
export class ServerClockMapper {
  private offsetMs: number | null = null

  reset(): void { this.offsetMs = null }

  /** Returns the client-clock timestamp for a tick. */
  map(serverTimeMs: number | undefined, receiveMs: number): number {
    if (serverTimeMs === undefined || !Number.isFinite(serverTimeMs)) return receiveMs
    const observed = receiveMs - serverTimeMs
    if (this.offsetMs === null) this.offsetMs = observed
    const drift = observed - this.offsetMs
    if (Math.abs(drift) > SNAP_GAP_MS) {
      // Server restart / clock step: hard re-anchor.
      this.offsetMs = observed
      return receiveMs
    }
    // Slow clock drift: slew the offset toward observed by at most
    // 5 ms per tick once drift exceeds 50 ms, so mapped tick times
    // never jump (a jump would look like a stall or a teleport).
    if (Math.abs(drift) > 50) {
      this.offsetMs += Math.max(-5, Math.min(5, drift))
    }
    return serverTimeMs + this.offsetMs
  }
}
