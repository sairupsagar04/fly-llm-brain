import { describe, expect, it } from 'vitest'
import {
  EXTRAP_TAU_MS, INTERP_DELAY_MS, MAX_EXTRAP_MS, MAX_INTERP_DELAY_MS,
  PoseBuffer, ServerClockMapper,
  lerpAngle, quatFromPose, slerpQuat, wrapAngle, type PoseSample,
} from './poseBuffer'
import { flapHz, wingBlurAmount } from './wingBlur'

const sample = (tMs: number, x: number, patch: Partial<PoseSample> = {}): PoseSample => ({
  tMs, pos: [x, 1.6, 0], vel: [1, 0, 0], heading: 0, pitch: 0, roll: 0,
  wingSpeed: 1, ...patch,
})

describe('PoseBuffer bracketing interpolation', () => {
  it('interpolates pos/vel/wing between the two bracketing ticks', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0, { wingSpeed: 0.5 }))
    b.push(sample(1100, 1, { wingSpeed: 1.5 }))
    // render at 1150 → target 1050, halfway between ticks
    const pose = b.sampleAt(1150)!
    expect(pose.mode).toBe('interp')
    expect(pose.pos[0]).toBeCloseTo(0.5, 6)
    expect(pose.wingSpeed).toBeCloseTo(1.0, 6)
  })

  it('holds the first pose before the buffer fills (startup)', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 2))
    const pose = b.sampleAt(1010)! // target 910 < first tick
    expect(pose.mode).toBe('hold')
    expect(pose.pos[0]).toBe(2)
  })

  it('returns null on an empty buffer (paused/never connected)', () => {
    expect(new PoseBuffer().sampleAt(5000)).toBeNull()
  })

  it('discards stale and out-of-order packets', () => {
    const b = new PoseBuffer()
    expect(b.push(sample(1000, 0, { seq: 5 }))).toBe('accepted')
    expect(b.push(sample(990, 9, { seq: 4 }))).toBe('stale')
    expect(b.push(sample(1000, 9, { seq: 6 }))).toBe('stale') // same tMs
    expect(b.push(sample(1055, 1, { seq: 5 }))).toBe('stale') // seq not advancing
    expect(b.depth).toBe(1)
  })
})

describe('angle wrap handling', () => {
  it('lerpAngle crosses the ±π seam the short way', () => {
    const mid = lerpAngle(3.1, -3.1, 0.5)
    expect(Math.abs(wrapAngle(mid))).toBeCloseTo(Math.PI, 6)
    expect(lerpAngle(0, Math.PI / 2, 0.5)).toBeCloseTo(Math.PI / 4, 6)
  })

  it('heading interpolates across the seam, not the long way round', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0, { heading: 3.1 }))
    b.push(sample(1100, 0, { heading: -3.1 }))
    const pose = b.sampleAt(1150)!
    expect(Math.abs(wrapAngle(pose.heading))).toBeCloseTo(Math.PI, 5)
  })

  it('quaternion slerp takes the shortest arc and handles q ≡ −q', () => {
    const a = quatFromPose(3.1, 0, 0)
    const c = quatFromPose(-3.1, 0, 0)
    const mid = slerpQuat(a, c, 0.5)
    const expected = quatFromPose(Math.PI, 0, 0)
    const dot = Math.abs(mid.reduce((acc, v, i) => acc + v * expected[i], 0))
    expect(dot).toBeCloseTo(1, 5)
    const neg: typeof a = [-a[0], -a[1], -a[2], -a[3]]
    const same = slerpQuat(a, neg, 0.5)
    expect(Math.abs(same.reduce((acc, v, i) => acc + v * a[i], 0))).toBeCloseTo(1, 5)
  })
})

describe('stall extrapolation clamp', () => {
  it('extrapolates with velocity briefly, then holds (never runs away)', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0))
    b.push(sample(1055, 0.055))
    // target = newest + 100ms: inside the extrapolation window.
    // Damped: travel = tau*(1-e^(-t/tau)), strictly less than the
    // old linear vel*t overshoot that snapped back on resume.
    const damped = (ms: number) =>
      (EXTRAP_TAU_MS * (1 - Math.exp(-ms / EXTRAP_TAU_MS))) / 1000
    const ext = b.sampleAt(1055 + INTERP_DELAY_MS + 100)!
    expect(ext.mode).toBe('extrap')
    expect(ext.pos[0]).toBeCloseTo(0.055 + damped(100), 6)
    expect(ext.pos[0]).toBeLessThan(0.055 + 0.1)
    // target far past newest: clamped at MAX_EXTRAP_MS, then hold
    const held = b.sampleAt(1055 + INTERP_DELAY_MS + 5000)!
    expect(held.mode).toBe('hold')
    expect(held.pos[0]).toBeCloseTo(0.055 + damped(MAX_EXTRAP_MS), 6)
    expect(held.newestAgeMs).toBe(5000 + INTERP_DELAY_MS)
  })

  it('render head never exceeds newest + MAX_EXTRAP under clock skew', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0))
    // client clock far ahead of tick timeline (skewed anchor)
    const pose = b.sampleAt(1_000_000)!
    expect(pose.pos[0]).toBeLessThanOrEqual(MAX_EXTRAP_MS / 1000 + 1e-9)
  })
})

describe('snap detection (reset / teleport / reconnect)', () => {
  it('a >4 m jump clears history instead of gliding', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0))
    b.push(sample(1055, 0.1))
    const before = b.snapCounter
    expect(b.push(sample(1110, 10))).toBe('snapped')
    expect(b.snapCounter).toBe(before + 1)
    expect(b.depth).toBe(1)
    expect(b.sampleAt(1210)!.pos[0]).toBeCloseTo(10, 6)
  })

  it('seq regression (backend restart) snaps', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0, { seq: 100 }))
    expect(b.push(sample(1055, 0.1, { seq: 1 }))).toBe('snapped')
  })

  it('a long tick gap (reconnect) snaps', () => {
    const b = new PoseBuffer()
    b.push(sample(1000, 0))
    expect(b.push(sample(1000 + 5000, 0.2))).toBe('snapped')
  })

  it('normal 18 Hz ticks never snap', () => {
    const b = new PoseBuffer()
    for (let i = 0; i < 36; i++) {
      expect(b.push(sample(1000 + i * (1000 / 18), i * 0.1, { seq: i }))).toBe('accepted')
    }
    expect(b.snapCounter).toBe(0)
  })
})

describe('ServerClockMapper', () => {
  it('falls back to receive time when the server sends no timestamp', () => {
    const m = new ServerClockMapper()
    expect(m.map(undefined, 1234)).toBe(1234)
  })

  it('preserves server spacing under network jitter', () => {
    const m = new ServerClockMapper()
    // server ticks every 55.6ms; receive times jitter by ±20ms
    const t0 = m.map(10_000, 500)
    const t1 = m.map(10_055.6, 500 + 75) // arrived 20ms late
    const t2 = m.map(10_111.2, 500 + 95) // arrived early
    expect(t1 - t0).toBeCloseTo(55.6, 5)
    expect(t2 - t1).toBeCloseTo(55.6, 5)
  })

  it('slews slowly under clock drift instead of jumping', () => {
    const m = new ServerClockMapper()
    m.map(0, 1000) // anchor offset 1000
    // server clock runs fast: observed offset shrinks 100ms at once
    const mapped = m.map(10_000, 10_900)
    expect(Math.abs(mapped - (10_000 + 1000))).toBeLessThanOrEqual(5)
  })

  it('hard re-anchors on server restart (huge drift)', () => {
    const m = new ServerClockMapper()
    m.map(1_700_000_000_000, 1000)
    expect(m.map(500, 2000)).toBe(2000)
  })
})

describe('staircase metric: 18 Hz ticks rendered at 60 fps', () => {
  it('max per-frame pose delta drops from tick-step to frame-step', () => {
    // Fly cruising at 2 m/s, heading turning 0.5 rad/s; backend 18 Hz.
    const speed = 2, turn = 0.5, tickHz = 18, fps = 60, seconds = 3
    const b = new PoseBuffer()
    const tickAt = (i: number) => sample(i * (1000 / tickHz), speed * (i / tickHz), {
      vel: [speed, 0, 0], heading: turn * (i / tickHz), seq: i,
    })
    for (let i = 0; i <= tickHz * seconds; i++) b.push(tickAt(i))

    // BEFORE: raw tick pose held between ticks (old App/FlyModel target,
    // camera read this directly). Sampled at 60 fps.
    let rawMax = 0, rawPrev = 0
    // AFTER: interpolation buffer sampled at 60 fps.
    let interpMax = 0, interpPrev: number | null = null
    let interpHeadingMax = 0, headingPrev: number | null = null
    for (let f = 0; f <= fps * seconds; f++) {
      const nowMs = f * (1000 / fps)
      const rawTick = Math.min(Math.floor(nowMs / (1000 / tickHz)), tickHz * seconds)
      const rawX = speed * (rawTick / tickHz)
      if (f > 0) rawMax = Math.max(rawMax, Math.abs(rawX - rawPrev))
      rawPrev = rawX

      const pose = b.sampleAt(nowMs + INTERP_DELAY_MS)
      if (pose) {
        if (interpPrev !== null) {
          interpMax = Math.max(interpMax, Math.abs(pose.pos[0] - interpPrev))
        }
        if (headingPrev !== null) {
          interpHeadingMax = Math.max(
            interpHeadingMax, Math.abs(wrapAngle(pose.heading - headingPrev)))
        }
        interpPrev = pose.pos[0]
        headingPrev = pose.heading
      }
    }
    // Raw staircase: whole tick step lands in one frame (2/18 ≈ 0.111 m),
    // zero movement in the other ~2.3 frames.
    expect(rawMax).toBeCloseTo(speed / tickHz, 3)
    // Interpolated: ~one frame step (2/60 ≈ 0.033 m), every frame.
    expect(interpMax).toBeCloseTo(speed / fps, 2)
    expect(interpMax).toBeLessThan(rawMax / 3)
    expect(interpHeadingMax).toBeCloseTo(turn / fps, 2)
    // Evidence line for the report (visible in test output).
    console.info(
      `[staircase] raw max/frame=${rawMax.toFixed(4)}m ` +
      `interp max/frame=${interpMax.toFixed(4)}m ` +
      `heading max/frame=${interpHeadingMax.toFixed(4)}rad`)
  })
})

describe('wing blur', () => {
  it('flight wing speeds are in the strobe zone and fully blurred', () => {
    expect(flapHz(1)).toBeGreaterThan(8)
    expect(wingBlurAmount(1, false)).toBe(1)
    expect(wingBlurAmount(1.6, false)).toBe(1)
  })
  it('landed wings never blur; slow flap stays literal', () => {
    expect(wingBlurAmount(1, true)).toBe(0)
    expect(wingBlurAmount(0, false)).toBeGreaterThan(0) // 8.75 Hz: mostly blur
    expect(wingBlurAmount(-0.5, false)).toBe(0) // 5.2 Hz: literal
  })
})

describe('adaptive interpolation delay (bursty spiking ticks)', () => {
  it('widens delay under 200ms tick gaps so target stays bracketed', () => {
    const b = new PoseBuffer()
    // spiking cadence: ticks every 200ms instead of 55ms
    for (let i = 0; i < 12; i++) b.push(sample(1000 + i * 200, i * 0.2, { seq: i }))
    expect(b.effectiveDelayMs).toBeGreaterThan(180)
    expect(b.effectiveDelayMs).toBeLessThanOrEqual(MAX_INTERP_DELAY_MS)
    // 150ms after the newest tick: with the old fixed 100ms delay
    // the target would extrapolate; adaptive delay interpolates.
    const pose = b.sampleAt(1000 + 11 * 200 + 150)!
    expect(pose.mode).toBe('interp')
    expect(pose.delayMs).toBe(b.effectiveDelayMs)
    expect(pose.newestAgeMs).toBe(150)
  })

  it('keeps the 100ms delay at normal 18Hz cadence', () => {
    const b = new PoseBuffer()
    for (let i = 0; i < 24; i++) {
      b.push(sample(1000 + i * (1000 / 18), i * 0.1, { seq: i }))
    }
    expect(b.effectiveDelayMs).toBe(INTERP_DELAY_MS)
  })

  it('large latency step slews the clock mapper faster than 5ms/tick', () => {
    const m = new ServerClockMapper()
    m.map(0, 1000) // anchor offset 1000
    // observed offset jumps +300ms (latency step): one tick must
    // recover a meaningful slice, not 5ms of a 300ms age spike
    const mapped = m.map(10_000, 11_300)
    expect(mapped - (10_000 + 1000)).toBeGreaterThan(5)
    expect(mapped - (10_000 + 1000)).toBeLessThanOrEqual(25)
  })
})

describe('visual continuity guard (teleport regression)', () => {
  it('bursty tick delivery never moves the visual pose > speed bound/frame', () => {
    const b = new PoseBuffer()
    // 18 ticks of flight (1 m apart in x) all delivered in one burst
    // with compressed receive timestamps -- the old teleport.
    for (let i = 0; i < 18; i++) b.push(sample(1000 + i * 2, i * 0.25, { seq: i }))
    let prev = b.sampleAt(1100)!.pos
    for (let f = 1; f <= 60; f++) {
      const pose = b.sampleAt(1100 + f * 16.7)!
      const step = Math.hypot(pose.pos[0] - prev[0], pose.pos[1] - prev[1],
        pose.pos[2] - prev[2])
      expect(step).toBeLessThanOrEqual(5.5 * 0.0167 + 0.021)
      prev = pose.pos
    }
  })
})
