import { describe, expect, it } from 'vitest'
import {
  CompanionGuard, SOCIAL_KIND, mergeSocialChannels, socialStimulus,
} from './social'

describe('social sensing (modelled, labelled)', () => {
  it('odor/vision side follows bearing, strength falls with distance', () => {
    const nearRight = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, -1], [1.5, 1.6, -1.5], [0, 0, -1])
    expect(nearRight.side).toBeGreaterThan(0)
    expect(nearRight.odorRight).toBeGreaterThan(nearRight.odorLeft)
    expect(nearRight.kind).toBe(SOCIAL_KIND)
    const far = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, -1], [5, 1.6, -5], [0, 0, -1])
    expect(far.odorRight).toBeLessThan(nearRight.odorRight)
    const left = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, -1], [-1.5, 1.6, -1.5], [0, 0, -1])
    expect(left.odorLeft).toBeGreaterThan(left.odorRight)
  })

  it('looming only on fast close approach, capped', () => {
    const headOn = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, -2], [0, 1.6, -1.5], [0, 0, 2])
    expect(headOn.closingSpeed).toBeGreaterThan(0.8)
    expect(headOn.looming).toBeGreaterThan(0)
    expect(headOn.looming).toBeLessThanOrEqual(0.45)
    const parallel = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, -2], [0.5, 1.6, -1.5], [0, 0, -2])
    expect(parallel.looming).toBe(0)
  })

  it('merge takes max, never sums past 1', () => {
    const stim = socialStimulus(
      [0, 1.6, 0], 0, [0, 0, 0], [0.5, 1.6, -0.5], [0, 0, 0])
    const merged = mergeSocialChannels(
      { odor_left: 0.9, odor_right: 0.1 }, stim)
    expect(merged.odor_left).toBe(0.9)
    expect(merged.odor_right).toBeGreaterThanOrEqual(0.1)
    expect(merged.odor_right).toBeLessThanOrEqual(1)
  })

  it('guard sheds after sustained over-budget ticks, no oscillation', () => {
    const guard = new CompanionGuard(3)
    expect(guard.observe(10)).toBe(true)
    expect(guard.observe(40)).toBe(true)
    expect(guard.observe(40)).toBe(true)
    expect(guard.observe(40)).toBe(false)
    expect(guard.observe(5)).toBe(false) // stays shed until reset
    guard.reset()
    expect(guard.observe(5)).toBe(true)
  })
})
