import { describe, expect, it } from 'vitest'
import { terrainHeight } from './engine'
import {
  formatXZ, placementLanding, resolvePlacementPoint,
  PLACEMENT_MAX_RADIUS, THREAT_SPAWN_HEIGHT,
} from './placement'

describe('placement resolver (ghost == landing)', () => {
  it('snaps y to terrainHeight at the exact XZ', () => {
    const g = resolvePlacementPoint([3.2, 99, -4.1])!
    expect(g[0]).toBeCloseTo(3.2)
    expect(g[2]).toBeCloseTo(-4.1)
    expect(g[1]).toBeCloseTo(terrainHeight(3.2, -4.1))
  })

  it('is idempotent: resolving the ghost point again changes nothing', () => {
    const ghost = resolvePlacementPoint([7.5, 0, 9.25])!
    expect(resolvePlacementPoint(ghost)).toEqual(ghost)
  })

  it('placement at the edge clamps onto the meadow ring (ghost shows it)', () => {
    const g = resolvePlacementPoint([80, 0, 60])! // r=100
    expect(Math.hypot(g[0], g[2])).toBeCloseTo(PLACEMENT_MAX_RADIUS)
    expect(g[0] / g[2]).toBeCloseTo(80 / 60) // direction preserved
    expect(g[1]).toBeCloseTo(terrainHeight(g[0], g[2]))
  })

  it('non-finite raycast points resolve to null, never garbage coords', () => {
    expect(resolvePlacementPoint([NaN, 0, 0])).toBeNull()
    expect(resolvePlacementPoint([0, 0, Infinity])).toBeNull()
  })

  it('landing offsets: food lifted, obstacle grounded, threat +2.2', () => {
    const ground = resolvePlacementPoint([1, 0, 2])!
    expect(placementLanding('obstacle', ground)).toEqual(ground)
    expect(placementLanding('food', ground)[1]).toBeCloseTo(ground[1] + 0.32)
    expect(placementLanding('threat', ground)[1])
      .toBeCloseTo(ground[1] + THREAT_SPAWN_HEIGHT)
    for (const kind of ['food', 'obstacle', 'threat'] as const) {
      const l = placementLanding(kind, ground)
      expect(l[0]).toBe(ground[0])
      expect(l[2]).toBe(ground[2])
    }
  })

  it('formatXZ is compact and never prints -0.0', () => {
    expect(formatXZ([3.24, 0, -4.06])).toBe('(3.2, -4.1)')
    expect(formatXZ([-0.01, 0, 0])).toBe('(0.0, 0.0)')
  })
})
