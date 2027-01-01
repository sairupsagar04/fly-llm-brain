/** First-30-seconds onboarding sequence. This is a checklist of
 * viewer actions, not a scripted demo: each step arms a real
 * control and the outcome is whatever the live pipeline measures
 * (including failure). Steps can be done in any order, skipped,
 * or dismissed entirely. */
export type OnboardingStepId = 'food' | 'threat' | 'pure' | 'silence'

export interface OnboardingStep {
  id: OnboardingStepId
  title: string
  detail: string
  actionLabel: string
}

export const ONBOARDING_STEPS: readonly OnboardingStep[] = [
  {
    id: 'food',
    title: 'Place food anywhere',
    detail: 'Click the meadow to drop sugar. Watch the causality ' +
      'trace: odor steering is mostly the labelled interface ' +
      'term — that split is the point.',
    actionLabel: 'Place food trial',
  },
  {
    id: 'threat',
    title: 'Drop a threat',
    detail: 'A looming predator drives LPLC2 → DNp01 giant fiber ' +
      '→ escape. This chain is connectome-carried (p=0.005 ' +
      'vs shuffled nulls).',
    actionLabel: 'Place threat trial',
  },
  {
    id: 'pure',
    title: 'Flip PURE connectome',
    detail: 'Zeroes the hand-set interface term. Vision/looming ' +
      'survive (100/100 seeds); odor approach collapses ' +
      '(~0/100). Try food again and see it fail honestly.',
    actionLabel: 'Toggle pure connectome',
  },
  {
    id: 'silence',
    title: 'Silence DNp01',
    detail: 'Cuts the giant fiber in-graph. Escape latency ' +
      'degrades (measured 1 → 11 ticks in the mission trial). ' +
      'Toggle again to restore.',
    actionLabel: 'Cut / restore DNp01',
  },
] as const

export const ONBOARDING_STORAGE_KEY = 'fly-start-here-dismissed-v1'

export function nextOnboardingStep(
  done: ReadonlySet<OnboardingStepId>,
): OnboardingStep | null {
  return ONBOARDING_STEPS.find(s => !done.has(s.id)) ?? null
}

export function onboardingProgress(
  done: ReadonlySet<OnboardingStepId>,
): { done: number; total: number; complete: boolean } {
  const n = ONBOARDING_STEPS.filter(s => done.has(s.id)).length
  return { done: n, total: ONBOARDING_STEPS.length,
    complete: n === ONBOARDING_STEPS.length }
}
