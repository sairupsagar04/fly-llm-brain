import { describe, expect, it } from 'vitest'
import { DPR_TIERS, initialQuality, nextQuality } from './quality'

describe('adaptive DPR quality', () => {
  it('does not downshift on a brief fps spike', () => {
    let q = initialQuality(0)
    q = nextQuality(q, 30, 4000)
    q = nextQuality(q, 60, 4500)
    expect(DPR_TIERS[q.tier]).toBe(1.5)
  })
  it('downshifts after sustained low fps, one tier per cooldown', () => {
    let q = initialQuality(0)
    q = nextQuality(q, 40, 4000)
    q = nextQuality(q, 40, 6100)
    expect(DPR_TIERS[q.tier]).toBe(1.25)
    q = nextQuality(q, 40, 7000)
    q = nextQuality(q, 40, 9200) // sustained but cooldown from 6100 ends 9100
    expect(DPR_TIERS[q.tier]).toBe(1)
  })
  it('upshifts only after long headroom (hysteresis band 50-58 holds)', () => {
    let q = { ...initialQuality(0), tier: 0 }
    q = nextQuality(q, 55, 4000)
    q = nextQuality(q, 55, 12000)
    expect(q.tier).toBe(0)
    q = nextQuality(q, 60, 13000)
    q = nextQuality(q, 60, 18100)
    expect(q.tier).toBe(1)
  })
})
