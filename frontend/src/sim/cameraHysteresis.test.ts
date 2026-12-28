import { describe, expect, it } from 'vitest'
import {
  CameraBranchHysteresis, classifyBranch, snapToShadowTexel,
} from './cameraHysteresis'
import type { Vec3 } from './engine'

const fly: Vec3 = [0, 1.6, 0]
const desired: Vec3 = [0, 4.3, 6.8]

describe('classifyBranch', () => {
  it('clear when output ≈ desired', () => {
    expect(classifyBranch(fly, desired, [...desired] as Vec3)).toBe('clear')
  })
  it('stop when output falls well short of desired distance', () => {
    expect(classifyBranch(fly, desired, [0, 3, 3])).toBe('stop')
  })
  it('lift when output rises well above desired height', () => {
    expect(classifyBranch(fly, desired, [0, 5.5, 2])).toBe('lift')
  })
})

describe('CameraBranchHysteresis', () => {
  it('holds the branch through frame-to-frame flicker', () => {
    const h = new CameraBranchHysteresis()
    const stop: Vec3 = [0, 3.9, 6.0] // stop branch, near desired
    const clear: Vec3 = [...desired] as Vec3
    expect(h.update(fly, desired, clear)).toEqual(clear)
    // flicker: stop, clear, stop, clear… never persists 3 frames
    for (let i = 0; i < 6; i++) {
      const out = h.update(fly, desired, i % 2 === 0 ? stop : clear)
      expect(out).toEqual(clear)
    }
    expect(h.currentBranch).toBe('clear')
  })

  it('accepts a branch change that persists', () => {
    const h = new CameraBranchHysteresis()
    const stop: Vec3 = [0, 3.9, 6.0]
    h.update(fly, desired, [...desired] as Vec3)
    h.update(fly, desired, stop)
    h.update(fly, desired, stop)
    expect(h.update(fly, desired, stop)).toEqual(stop)
    expect(h.currentBranch).toBe('stop')
  })

  it('switches immediately on a large genuine geometry change', () => {
    const h = new CameraBranchHysteresis()
    h.update(fly, desired, [...desired] as Vec3)
    const lift: Vec3 = [0, 6.5, 1.5] // far from held target
    expect(h.update(fly, desired, lift)).toEqual(lift)
    expect(h.currentBranch).toBe('lift')
  })

  it('updates the target every frame within a branch', () => {
    const h = new CameraBranchHysteresis()
    h.update(fly, desired, [0, 4.3, 6.8])
    expect(h.update(fly, desired, [0.2, 4.3, 6.7])).toEqual([0.2, 4.3, 6.7])
  })
})

describe('snapToShadowTexel', () => {
  const dir: Vec3 = [16, 22, 9]
  const len = Math.hypot(...dir)
  const unit: Vec3 = [dir[0] / len, dir[1] / len, dir[2] / len]

  it('is idempotent and moves the centre by less than one texel', () => {
    const centre: Vec3 = [3.37, 1.6, -2.91]
    const snapped = snapToShadowTexel(centre, unit, 16, 2048)
    const again = snapToShadowTexel(snapped, unit, 16, 2048)
    const texel = 32 / 2048
    expect(Math.hypot(
      snapped[0] - centre[0], snapped[1] - centre[1], snapped[2] - centre[2],
    )).toBeLessThan(texel)
    expect(again[0]).toBeCloseTo(snapped[0], 9)
    expect(again[1]).toBeCloseTo(snapped[1], 9)
    expect(again[2]).toBeCloseTo(snapped[2], 9)
  })

  it('sub-texel fly movement does not move the shadow grid', () => {
    const a = snapToShadowTexel([3.0, 1.6, -2.0], unit, 16, 2048)
    const b = snapToShadowTexel([3.004, 1.6, -2.0], unit, 16, 2048)
    expect(b).toEqual(a)
  })
})
