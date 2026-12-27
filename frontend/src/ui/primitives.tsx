import type { ButtonHTMLAttributes, ReactNode } from 'react'

/**
 * Layer 4 — instancing: one component system reused everywhere.
 * Visuals live in index.css (.btn, .segmented, .ledger-section, .bar,
 * .chip, .notice, .field) so every instance shares hover / focus /
 * active / disabled / loading / empty / error states.
 */

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'default' | 'primary' | 'danger' | 'ghost'
  active?: boolean
  loading?: boolean
}

export function Button({ variant = 'default', active, loading, className = '', children, disabled, ...rest }: BtnProps) {
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      aria-pressed={active === undefined ? rest['aria-pressed'] : active}
      className={`btn btn-${variant}${active ? ' is-active' : ''}${loading ? ' is-loading' : ''} ${className}`}
    >
      {loading ? <span className="btn-spinner" aria-hidden /> : null}
      {children}
    </button>
  )
}

export function Segmented<T extends string>({ label, value, options, onChange, tone = 'ink' }: {
  label: string
  value: T
  options: readonly (readonly [T, string])[]
  onChange: (v: T) => void
  tone?: 'ink' | 'accent'
}) {
  return (
    <div className={`segmented segmented-${tone}`} role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={value === v}
          className={value === v ? 'is-active' : ''}
          onClick={() => onChange(v)}>
          {text}
        </button>
      ))}
    </div>
  )
}

export function Section({ title, aside, children, label }: {
  title: ReactNode
  aside?: ReactNode
  children: ReactNode
  label?: string
}) {
  return (
    <section className="ledger-section" aria-label={label}>
      <div className="ledger-head">
        <h2>{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  )
}

export function Bar({ label, v, color }: { label: string; v: number; color?: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, v)) * 100)
  return (
    <div className="bar" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={1} aria-valuenow={Number(v.toFixed(2))}>
      <span className="bar-label">{label}</span>
      <span className="bar-track">
        <span className="bar-fill" style={{ width: `${pct}%`, ...(color ? { background: color } : {}) }} />
      </span>
      <span className="bar-value">{v.toFixed(2)}</span>
    </div>
  )
}

export function Chip({ children, dark }: { children: ReactNode; dark?: boolean }) {
  return <span className={`chip${dark ? ' chip-dark' : ''}`}>{children}</span>
}

export function Notice({ children, tone = 'warn' }: { children: ReactNode; tone?: 'warn' | 'error' | 'empty' }) {
  return <p className={`notice notice-${tone}`} role={tone === 'error' ? 'alert' : undefined}>{children}</p>
}

export function Stat({ k, v }: { k: string; v: ReactNode }) {
  return (
    <span className="stat">
      <span className="stat-k">{k}</span> <b className="stat-v">{v}</b>
    </span>
  )
}
