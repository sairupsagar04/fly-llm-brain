import { describe, expect, it } from 'vitest'
import { frameStats, perfExportText } from './perf'

describe('frame stats', () => {
  it('steady 60fps window', () => {
    const stats = frameStats(Array(120).fill(1000 / 60))!
    expect(stats.fps).toBeCloseTo(60, 0)
    expect(stats.p95Ms).toBeCloseTo(1000 / 60, 1)
    expect(stats.jankFrames).toBe(0)
  })

  it('jank shows in p99 / 1% low, not hidden by mean', () => {
    const frames = [...Array(118).fill(16.7), 80, 90]
    const stats = frameStats(frames)!
    expect(stats.jankFrames).toBe(2)
    expect(stats.low1Fps).toBeLessThan(20)
    expect(stats.p50Ms).toBeCloseTo(16.7, 1)
  })

  it('export labels device-only measurement', () => {
    const stats = frameStats(Array(60).fill(16.7))!
    const text = perfExportText(stats, {
      engineSource: 'worker', socialEnabled: true,
      devicePixelRatio: 2, viewport: '390x844', userAgent: 'test',
    })
    expect(text).toContain('social(second fly) on')
    expect(text).toContain('not a claim for other hardware')
  })

  it('too few frames -> null, never invented', () => {
    expect(frameStats([])).toBeNull()
    expect(frameStats([16.7])).toBeNull()
  })
})
