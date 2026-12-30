import { describe, expect, it } from 'vitest'
import {
  IDLE_MISSION, missionMetricLine, missionTimeFraction, parseMission,
} from './mission'

const raw = {
  phase: 'running', mission: 'forage', title: 'FORAGE',
  objective: 'Find sugar', stimulus: 'odor plume',
  stage: 'tracking odor plume', elapsed_s: 5, timeout_s: 35,
  remaining_s: 30, score: 0, reason: '',
  metrics: { distance_to_sugar_m: 2.5, odor_left: 0.5,
             odor_right: 0.4, taste_sweet: 0.1, feeding: 0 },
  targets: [{ pos: [-1, 0.32, 0], kind: 'sugar', label: 'SUGAR' }],
  gates: [], trace: [[0, 1.6, 6], [0.1, 1.5, 5.5]],
  demo: false, demo_queue: [], demo_results: [],
  honesty: 'scoring only',
}

describe('mission payload parsing', () => {
  it('parses a running mission', () => {
    const m = parseMission(raw)!
    expect(m.phase).toBe('running')
    expect(m.mission).toBe('forage')
    expect(m.targets[0].kind).toBe('sugar')
    expect(m.trace).toHaveLength(2)
    expect(missionTimeFraction(m)).toBeCloseTo(30 / 35)
    expect(missionMetricLine(m)).toContain('dist 2.50 m')
    expect(missionMetricLine(m)).toContain('odor L 0.50 / R 0.40')
  })

  it('older backends without mission parse as undefined', () => {
    expect(parseMission(undefined)).toBeUndefined()
    expect(parseMission(null)).toBeUndefined()
    expect(parseMission({ phase: 'bogus' })).toBeUndefined()
    expect(IDLE_MISSION.phase).toBe('idle')
  })

  it('escape metric line shows measured latencies', () => {
    const m = parseMission({
      ...raw, mission: 'escape',
      metrics: {
        trials: [{ condition: 'intact', latency_ticks: 1 }],
        current_trial: { condition: 'cut', escape_command: 0.3,
                         displacement_m: 2.1 },
      },
    })!
    expect(missionMetricLine(m)).toContain('intact 1 ticks')
    expect(missionMetricLine(m)).toContain('now cut')
  })

  it('failure reason and demo results survive parsing', () => {
    const m = parseMission({
      ...raw, phase: 'complete', demo: true,
      reason: 'missed gate 1',
      demo_results: [{ mission: 'forage', success: true, score: 850,
                       reason: 'landed', time_s: 11.9 },
                     { mission: 'obstacle', success: false, score: 0,
                       reason: 'missed gate 1', time_s: 4 }],
    })!
    expect(m.demo_results[1].success).toBe(false)
    expect(m.reason).toContain('missed gate')
  })
})
