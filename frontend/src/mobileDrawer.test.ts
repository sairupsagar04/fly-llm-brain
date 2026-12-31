/**
 * Mobile bottom-drawer regression: the base `.drawer-handle
 * { display:none }` rule once sat AFTER the max-width media query,
 * so equal specificity + later order hid the handle on mobile too
 * and the drawer could never be opened. Pin the rule order and
 * the safe-area offsets.
 */
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

const css = readFileSync(
  new URL('./index.css', import.meta.url), 'utf8')

describe('mobile bottom drawer', () => {
  it('base drawer-handle rule precedes the mobile media query', () => {
    const base = css.indexOf('.drawer-handle { display: none; }')
    const media = css.indexOf('@media (max-width: 760px)')
    expect(base).toBeGreaterThan(-1)
    expect(media).toBeGreaterThan(-1)
    expect(base).toBeLessThan(media)
    // and no second base rule after the media query re-hides it
    expect(css.lastIndexOf('.drawer-handle { display: none; }'))
      .toBe(base)
  })
  it('mobile media query shows the handle and offsets safe-area', () => {
    const media = css.slice(css.indexOf('@media (max-width: 760px)'))
    expect(media).toContain('.drawer-handle {')
    expect(media).toContain('display: flex')
    expect(media).toContain('safe-area-inset-bottom')
    expect(media).toContain('.rail.is-open')
  })
})
