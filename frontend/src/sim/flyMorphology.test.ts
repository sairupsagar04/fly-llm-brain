import { describe, expect, it } from 'vitest'
import {
  ABDOMEN_SEGMENTS, LEGS, WING_OUTLINE, WING_VEINS,
  bankFromTurnRate, escapeFlashStep, grassCountForTier,
  haltereAngle, legTuck, wingKinematics,
} from './flyMorphology'

describe('fly morphology', () => {
  it('abdomen tapers monotonically with alternating stripes', () => {
    expect(ABDOMEN_SEGMENTS).toHaveLength(6)
    for (let i = 1; i < 6; i++) {
      expect(ABDOMEN_SEGMENTS[i].radius).toBeLessThan(ABDOMEN_SEGMENTS[i - 1].radius)
      expect(ABDOMEN_SEGMENTS[i].z).toBeGreaterThan(ABDOMEN_SEGMENTS[i - 1].z)
      expect(ABDOMEN_SEGMENTS[i].stripe).not.toBe(ABDOMEN_SEGMENTS[i - 1].stripe)
    }
  })
  it('six legs, tripod gait phases, mirrored hips', () => {
    expect(LEGS).toHaveLength(6)
    const tripodA = LEGS.filter(l => l.phase === 0)
    const tripodB = LEGS.filter(l => l.phase === Math.PI)
    expect(tripodA).toHaveLength(3); expect(tripodB).toHaveLength(3)
    // each tripod mixes sides (L1,R2,L3 / R1,L2,R3)
    expect(new Set(tripodA.map(l => l.side)).size).toBe(2)
    expect(new Set(tripodB.map(l => l.side)).size).toBe(2)
  })
  it('wing outline closed-ish teardrop, veins inside span', () => {
    const xs = WING_OUTLINE.map(p => p[0])
    expect(Math.max(...xs)).toBeGreaterThan(0.75)
    expect(Math.min(...xs)).toBe(0)
    for (const vein of WING_VEINS) for (const [x] of vein) {
      expect(x).toBeGreaterThanOrEqual(0); expect(x).toBeLessThanOrEqual(0.82)
    }
  })
})

describe('animation math', () => {
  it('escape flash attacks fast, decays slower, ignores low escape', () => {
    expect(escapeFlashStep(0, 0.3, 0.016)).toBe(0)
    const up = escapeFlashStep(0, 1, 0.016)
    expect(up).toBeGreaterThan(0.1)
    const down = escapeFlashStep(1, 0, 0.016)
    expect(1 - down).toBeLessThan(up) // decay step smaller than attack step
    expect(escapeFlashStep(0.01, 0, 1)).toBe(0)
  })
  it('bank opposes turn rate and caps', () => {
    expect(bankFromTurnRate(1)).toBeLessThan(0)
    expect(bankFromTurnRate(-1)).toBeGreaterThan(0)
    expect(Math.abs(bankFromTurnRate(99))).toBeLessThanOrEqual(0.5)
  })
  it('wings fold landed, blur kills literal flap', () => {
    expect(wingKinematics(0, true, 0).amp).toBeLessThan(0.1)
    expect(wingKinematics(1.6, false, 1).amp).toBeLessThan(0.1)
    expect(wingKinematics(1.6, false, 0).amp).toBeGreaterThan(0.8)
  })
  it('halteres antiphase, still when landed', () => {
    expect(haltereAngle(0, 1, true)).toBe(0)
    expect(Math.sign(haltereAngle(Math.PI / 2, 1, false))).toBe(-1)
  })
  it('legs tuck with speed, stance when landed', () => {
    expect(legTuck(true, 5)).toBe(0)
    expect(legTuck(false, 5)).toBe(1)
    expect(legTuck(false, 0)).toBeGreaterThan(0)
  })
  it('grass counts scale with tier and clamp', () => {
    expect(grassCountForTier(2)).toBeGreaterThan(grassCountForTier(0))
    expect(grassCountForTier(99)).toBe(grassCountForTier(2))
    expect(grassCountForTier(-1)).toBe(grassCountForTier(0))
  })
})
