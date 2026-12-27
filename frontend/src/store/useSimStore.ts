import { create } from 'zustand'
import {
  createSim, initialPopulation, pushOutXZ, seedGenome, terrainHeight,
  type FlightState, type Food, type Genome, type Motor, type Obstacle,
  type ObstacleKind, type Sensory, type SimState, type Vec3,
} from '../sim/engine'

export type { FlightState, Food, Motor, Obstacle, Sensory, Vec3 }
export type CameraMode = 'orbit' | 'chase' | 'pov'
export type PlacementMode = 'none' | 'food' | 'obstacle' | 'threat'
export interface LlmInfo {
  prompt_summary: string; sensory_injection: Record<string, number>
  interpreted_intent: string; active_neurons: string[]; reasoning: string; latency_ms: number
}
export interface TrainingInfo {
  enabled: boolean; speed: 1 | 5 | 20; episode: number; generation: number
  reward: number; bestFitness: number; meanFitness: number; successRate: number
  history: number[]
}
export interface TickPayload {
  tick: number
  fly: { pos: Vec3; vel: Vec3; rot: Vec3; wing_speed: number }
  sensory: Sensory; motor: Motor; state: FlightState; llm: LlmInfo
  training?: TrainingInfo
}
export interface SimEvent { tick: number; text: string }

/** 60fps mutable simulation — outside React/Zustand. Zustand publishes at 10 Hz. */
export const simRef = {
  sim: createSim(11) as SimState,
  genome: seedGenome(7) as Genome,
  population: initialPopulation(12, 7) as Genome[],
  threatUntil: 0,
  threatPos: [3, 2.4, -3] as Vec3,
  threatFrom: [6, 4.5, -7] as Vec3,
  episodeTime: 0,
  generationSeed: 100,
}
export const trainingRef: TrainingInfo = {
  enabled: false, speed: 1, episode: 1, generation: 0,
  reward: 0, bestFitness: 0, meanFitness: 0, successRate: 0, history: [],
}

let nextId = 100
const ob = (kind: ObstacleKind, x: number, z: number, radius: number, height: number): Obstacle =>
  ({ id: nextId++, kind, pos: [x, terrainHeight(x, z), z], radius, height })

function defaultObstacles(): Obstacle[] {
  nextId = 1
  return [
    ob('post', -4.5, -3.2, 0.11, 1.2), ob('post', -3, -3.5, 0.11, 1.2),
    ob('post', -1.5, -3.8, 0.11, 1.2), ob('post', 0, -4, 0.11, 1.2),
    ob('post', 1.5, -4.2, 0.11, 1.2), ob('post', 3, -4.3, 0.11, 1.2),
    ob('rock', 3.4, 1.6, 0.55, 0.55), ob('rock', -4.2, 2.8, 0.45, 0.45),
    ob('rock', 6.5, -6, 0.75, 0.7), ob('rock', -7.5, -4.5, 0.65, 0.55),
    ob('bush', -3.2, -6.5, 0.65, 0.9), ob('bush', 5.2, 4.2, 0.7, 0.95),
    ob('bush', -7, 0.5, 0.6, 0.85), ob('bush', 8.5, 0.5, 0.8, 1.05),
    ob('tree', -9.5, -8.5, 0.34, 6.2), ob('tree', 10.5, -7, 0.38, 6.6),
    ob('tree', -11, 5.5, 0.36, 6.4), ob('tree', 11.5, 6, 0.33, 5.9),
    ob('tree', 0.5, -13, 0.4, 6.8),
    ob('branch', 1.2, 4.6, 0.55, 0.35), ob('branch', -4.8, -6.8, 0.6, 0.35),
    ob('flower', -1.8, 3.2, 0.3, 0.55), ob('flower', 3.6, -1.2, 0.3, 0.55),
    ob('flower', -6, 5.5, 0.35, 0.6), ob('flower', 6.2, 6.8, 0.35, 0.6),
  ]
}
function defaultFoods(): Food[] {
  return [
    { id: 1, pos: [-2.6, terrainHeight(-2.6, -4.6) + 0.32, -4.6] },
    { id: 2, pos: [5.2, terrainHeight(5.2, 2.2) + 0.32, 2.2] },
  ]
}

interface SimStore {
  tick: number; state: FlightState; sensory: Sensory; motor: Motor; llm: LlmInfo
  events: SimEvent[]; obstacles: Obstacle[]; foods: Food[]
  paused: boolean; cameraMode: CameraMode
  connection: 'mock' | 'connected' | 'connecting'
  lightOn: boolean; threatActive: boolean; placement: PlacementMode
  training: TrainingInfo
  setTelemetry: (p: TickPayload) => void
  setConnection: (c: SimStore['connection']) => void
  setPlacement: (m: PlacementMode) => void
  placeAt: (point: Vec3) => void
  addObstacle: () => void; removeObstacle: () => void
  triggerThreat: (at?: Vec3) => void; dropFood: () => void
  togglePause: () => void; resetFly: () => void
  setCamera: (m: CameraMode) => void; toggleLight: () => void
  setTraining: (patch: Partial<Pick<TrainingInfo, 'enabled' | 'speed'>>) => void
}

const initialLlm: LlmInfo = {
  prompt_summary: 'Meadow nominal; odor gradient weak, no looming stimulus.',
  sensory_injection: { vision_center: 0.05, odor_left: 0.08, odor_right: 0.1 },
  interpreted_intent: 'Cruise with saccades, sample the odor plume.',
  active_neurons: ['LC4', 'ORN', 'DNa02'],
  reasoning: 'Mock translator only — no backend/Ollama call made.',
  latency_ms: 0,
}

export const useSimStore = create<SimStore>((set, get) => ({
  tick: 0, state: 'CRUISING',
  sensory: simRef.sim.sensory, motor: simRef.sim.motor, llm: initialLlm,
  events: [{ tick: 0, text: 't=0 | Outdoor mock simulation started' }],
  obstacles: defaultObstacles(), foods: defaultFoods(),
  paused: false, cameraMode: 'chase', connection: 'connecting',
  lightOn: true, threatActive: false, placement: 'none',
  training: { ...trainingRef },
  setTelemetry: (p) => set(s => {
    // Dedupe: state flapping (AVOIDING↔FORAGING) used to spam the log.
    // Log at most one event per ~2.5s, except escapes/landings.
    const lastTick = s.events[0]?.tick ?? -999
    const urgent = p.state === 'EVADING' || p.state === 'LANDED'
    const changed = p.state !== s.state && (urgent || p.tick - lastTick >= 25)
    const events = changed
      ? [{ tick: p.tick, text: `t=${p.tick} | ${p.llm.prompt_summary} → ${p.state}` }, ...s.events].slice(0, 5)
      : s.events
    return {
      tick: p.tick, state: p.state, sensory: p.sensory, motor: p.motor, llm: p.llm, events,
      training: p.training ? { ...p.training, history: [...p.training.history] } : s.training,
    }
  }),
  setConnection: (connection) => set({ connection }),
  setPlacement: (placement) => set({ placement }),
  placeAt: (point) => {
    const mode = get().placement
    if (mode === 'none') return
    point = pushOutXZ(point, simRef.sim.pos, 2.6) // never spawn on the fly/camera
    const y = terrainHeight(point[0], point[2])
    if (mode === 'food') {
      set(s => ({ foods: [...s.foods.slice(-5), { id: nextId++, pos: [point[0], y + 0.32, point[2]] as Vec3 }] }))
    } else if (mode === 'obstacle') {
      const kinds: ObstacleKind[] = ['rock', 'bush', 'post', 'branch']
      const kind = kinds[nextId % kinds.length]
      const dims: Record<string, [number, number]> = { rock: [0.55, 0.55], bush: [0.65, 0.9], post: [0.11, 1.2], branch: [0.45, 0.3] }
      const [radius, height] = dims[kind]
      set(s => ({ obstacles: [...s.obstacles, { id: nextId++, kind, pos: [point[0], y, point[2]] as Vec3, radius, height }] }))
    } else if (mode === 'threat') {
      get().triggerThreat([point[0], y + 2.2, point[2]])
    }
    set({ placement: 'none' })
  },
  addObstacle: () => {
    const a = Math.random() * Math.PI * 2, r = 5 + Math.random() * 5
    const [x, , z] = pushOutXZ([Math.cos(a) * r, 0, Math.sin(a) * r], simRef.sim.pos, 4)
    const kinds: ObstacleKind[] = ['rock', 'bush', 'post', 'flower']
    const kind = kinds[nextId % kinds.length]
    const dims: Record<string, [number, number]> = { rock: [0.55, 0.55], bush: [0.65, 0.9], post: [0.11, 1.2], flower: [0.25, 0.5] }
    const [radius, height] = dims[kind]
    set(s => ({ obstacles: [...s.obstacles, { id: nextId++, kind, pos: [x, terrainHeight(x, z), z] as Vec3, radius, height }] }))
  },
  removeObstacle: () => set(s => ({ obstacles: s.obstacles.slice(0, -1) })),
  triggerThreat: (at) => {
    const st = simRef.sim
    const target: Vec3 = at ?? [
      st.pos[0] + Math.sin(st.heading) * 2.6,
      st.pos[1] + 0.5,
      st.pos[2] - Math.cos(st.heading) * 2.6,
    ]
    simRef.threatPos = [...target] as Vec3
    simRef.threatFrom = [target[0] + 5, target[1] + 3.2, target[2] - 5]
    simRef.threatUntil = st.time + 3.2
    set({ threatActive: true })
  },
  dropFood: () => {
    const a = Math.random() * Math.PI * 2, r = 4.5 + Math.random() * 3.5
    const [x, , z] = pushOutXZ([Math.cos(a) * r, 0, Math.sin(a) * r], simRef.sim.pos, 3.5)
    set(s => ({ foods: [...s.foods.slice(-5), { id: nextId++, pos: [x, terrainHeight(x, z) + 0.32, z] as Vec3 }] }))
  },
  togglePause: () => set(s => ({ paused: !s.paused })),
  resetFly: () => {
    simRef.sim = createSim(11 + Math.floor(Math.random() * 1000))
    simRef.threatUntil = 0
    simRef.episodeTime = 0
    set({ threatActive: false })
  },
  setCamera: (cameraMode) => set({ cameraMode }),
  toggleLight: () => set(s => ({ lightOn: !s.lightOn })),
  setTraining: (patch) => {
    Object.assign(trainingRef, patch)
    set(s => ({ training: { ...s.training, ...patch } }))
  },
}))
