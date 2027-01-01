import { describe, expect, it } from 'vitest'
import {
  ONBOARDING_STEPS, nextOnboardingStep, onboardingProgress,
  type OnboardingStepId,
} from './onboarding'

describe('onboarding sequence', () => {
  it('is the four falsifiable viewer actions, in demo order', () => {
    expect(ONBOARDING_STEPS.map(s => s.id)).toEqual(
      ['food', 'threat', 'pure', 'silence'])
  })
  it('honesty is in the copy: odor interface, pure collapse', () => {
    const text = ONBOARDING_STEPS.map(s => s.detail).join(' ')
    expect(text).toContain('interface')
    expect(text).toContain('~0/100')
    expect(text).toContain('1 → 11 ticks')
  })
  it('next step skips done steps; complete when all done', () => {
    const done = new Set<OnboardingStepId>(['food', 'pure'])
    expect(nextOnboardingStep(done)?.id).toBe('threat')
    expect(onboardingProgress(done)).toEqual(
      { done: 2, total: 4, complete: false })
    const all = new Set<OnboardingStepId>(
      ['food', 'threat', 'pure', 'silence'])
    expect(nextOnboardingStep(all)).toBeNull()
    expect(onboardingProgress(all).complete).toBe(true)
  })
})
