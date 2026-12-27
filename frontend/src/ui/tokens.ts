/**
 * Fly-LLM-Brain design tokens (Layer 2 — material system).
 * Single source for values CSS cannot reach (SVG strokes/fills).
 * Keep in sync with the custom properties in src/index.css.
 * Identity: entomology field ledger — bone paper, ink, wing-cyan,
 * meadow green, amber, coral. No purple-blue gradient, no glass.
 */
export const tokens = {
  ink: '#17211c',
  paper: '#f4f1e6',
  surface: '#fffdf4',
  muted: '#4d5c51',
  line: '#c9c2ab',
  accent: '#0b6e8c', // wing cyan — excitatory / primary
  meadow: '#2e7d5b', // thrust / cruising
  amber: '#a85a12', // odor / warning text (AA on paper)
  amberFill: '#e8a33d',
  danger: '#b3312a', // escape / inhibitory text
  coral: '#d9534a', // inhibitory edges
  slate: '#365a6e', // proximity
  brown: '#7a4a1e', // landed
  mono: 'ui-monospace, SFMono-Regular, Menlo, monospace',
} as const

export type TokenName = keyof typeof tokens
