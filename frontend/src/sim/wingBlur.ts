/** Wing flap frequency implied by the old literal animation
 *  sin(t·(55+45·wing_speed)) rad/s. */
export const flapHz = (wingSpeed: number) => (55 + wingSpeed * 45) / (2 * Math.PI)

/**
 * 0 = literal flap readable, 1 = full motion blur. Crossfade 6→9 Hz:
 * above ~8 Hz a 60 fps display strobes the wing, so it becomes a
 * translucent blur sector whose opacity tracks wing_speed instead.
 * Landed wings fold/still, so blur is always 0 there.
 */
export function wingBlurAmount(wingSpeed: number, landed: boolean): number {
  if (landed) return 0
  const t = Math.min(1, Math.max(0, (flapHz(wingSpeed) - 6) / 3))
  return t * t * (3 - 2 * t) // smoothstep
}
