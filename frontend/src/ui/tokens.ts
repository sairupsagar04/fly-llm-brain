/**
 * Fly-LLM-Brain tactical HUD tokens.
 * Single source for values CSS cannot reach (SVG strokes/fills).
 * Keep in sync with the custom properties in src/index.css.
 * Identity: tactical nature-sim HUD — charcoal/slate surfaces,
 * phosphor cyan (excitatory), signal coral (inhibitory),
 * amber (odor/warning). Zero glass, zero blur, chamfered plates.
 */
export const tokens = {
  ink: '#d7e0e4',        // primary HUD text on charcoal
  paper: '#0d1114',      // rail background
  surface: '#151b20',    // plate background
  surface2: '#1b232a',
  muted: '#8a9aa3',
  line: '#2c383f',
  accent: '#35c4dc',     // phosphor cyan — excitatory / primary
  meadow: '#4cc38a',     // thrust / cruising
  amber: '#e8a33d',      // odor / warning
  amberFill: '#e8a33d',
  danger: '#e5484d',     // escape / threat
  coral: '#f0766b',      // inhibitory edges
  slate: '#7d97a8',      // proximity
  brown: '#c98f4e',      // landed
  mono: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
} as const

export type TokenName = keyof typeof tokens
