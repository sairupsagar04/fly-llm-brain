/**
 * Placement geometry — pure, headless-testable.
 *
 * Contract (Fix 1): the ghost preview and the placed object share ONE
 * resolver, so the ring the user sees is exactly where the object
 * lands. No push-out from the fly, no hidden offset: if the user
 * clicks on top of the fly, the object lands there and the log says
 * so. The only adjustment is clamping to the playable meadow radius
 * (placement at the terrain edge), and the ghost shows the clamped
 * point too, so ghost == landing still holds.
 */
import { terrainHeight, WORLD_RADIUS, type Vec3 } from './engine'

export type PlacementKind = 'food' | 'obstacle' | 'threat'

/** Clicks beyond this radius clamp onto the ring (ghost shows it). */
export const PLACEMENT_MAX_RADIUS = WORLD_RADIUS - 2
/** Threats spawn this far above the ground ring (ghost marker height). */
export const THREAT_SPAWN_HEIGHT = 2.2
/** Food centre height above terrain (matches FoodMesh disc offset). */
export const FOOD_LIFT = 0.32
/** Placed obstacles are always this rock — the ghost is a rock, so the
 *  landing must be a rock, not a cycled bush/post the ghost lied about. */
export const PLACED_OBSTACLE = { kind: 'rock', radius: 0.55, height: 0.55 } as const
/** Caps so rapid clicking cannot melt the frame budget (each food is a
 *  plume particle system; each obstacle a mesh + vision cylinder). */
export const MAX_FOODS = 6
export const MAX_OBSTACLES = 90

/**
 * Resolve a raw terrain raycast point to the exact ground point used
 * for both ghost and placement. Returns null for non-finite input
 * (raycast miss / NaN) so callers can hide the ghost instead of
 * placing at garbage coordinates.
 */
export function resolvePlacementPoint(raw: Vec3): Vec3 | null {
  const [x, , z] = raw
  if (!Number.isFinite(x) || !Number.isFinite(z)) return null
  const r = Math.hypot(x, z)
  const scale = r > PLACEMENT_MAX_RADIUS ? PLACEMENT_MAX_RADIUS / r : 1
  const cx = x * scale, cz = z * scale
  return [cx, terrainHeight(cx, cz), cz]
}

/** Where the placed thing's origin ends up, given the ground point. */
export function placementLanding(kind: PlacementKind, ground: Vec3): Vec3 {
  if (kind === 'food') return [ground[0], ground[1] + FOOD_LIFT, ground[2]]
  if (kind === 'threat') return [ground[0], ground[1] + THREAT_SPAWN_HEIGHT, ground[2]]
  return [...ground] as Vec3
}

/** Compact coordinate label for the event log: "(3.2, -4.1)". */
export function formatXZ(p: Vec3): string {
  const f = (v: number) => {
    const r = Math.round(v * 10) / 10
    return (Object.is(r, -0) ? 0 : r).toFixed(1)
  }
  return `(${f(p[0])}, ${f(p[2])})`
}
