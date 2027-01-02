/** Worker message protocol for the browser connectome engine. */
import type { Food, Obstacle } from '../engine'
import type { PackManifest } from './pack'
import type {
  Channels, Commands, ComponentSplit, ShuffleReport,
} from './rateSim'
import type { ChallengeMetrics, ClientChallengeId } from './world'

export interface PathwaysPayload {
  nodes: { id: string; role: string; label: string
           activation: number }[]
  edges: { pre: string; post: string; weight: number
           sign: 1 | -1; transmitter: string; contribution: number }[]
  top_motor_chain: string[]
  caveat: string
  source: string
}

export type WorkerIn =
  | { type: 'init'; manifestUrl: string; packUrl: string }
  | {
      type: 'tick'; seq: number; channels: Channels
      pure: boolean; gfCut: boolean
      silencedIds: string[]; shuffleSeed: number | null
      resetBrain: boolean
      /** Second fly (social): channels for a second RateSim state
       *  in the same worker, sent at half tick rate. Sensing is
       *  modelled conspecific geometry (sim/social.ts), labelled;
       *  no social circuit is claimed. */
      companionChannels?: Channels | null
    }
  | { type: 'reset' }
  | {
      type: 'bench'; id: number; challenge: ClientChallengeId
      seed: number; obstacles: Obstacle[]; foods: Food[]
    }

export interface BenchResultRow {
  pure: boolean
  success: boolean
  reason: string
  metrics: ChallengeMetrics
  wallMs: number
}

export type WorkerOut =
  | {
      type: 'ready'; manifest: PackManifest; loadMs: number
      indptr: Uint32Array; indices: Uint16Array; counts: Int16Array
      denom: Uint16Array; ids: Uint32Array; codes: Uint8Array
      nameIdx: Uint16Array; names: string[]
    }
  | {
      type: 'tickResult'; seq: number
      commands: Commands; commandsRaw: Commands
      components: Record<string, ComponentSplit>
      population: Record<string, number>
      populationBySide: Record<string, number>
      pools: Record<string, { mean: number | null; count: number }>
      pathways: PathwaysPayload
      activations: Float32Array
      diagnostics: { maxAbs: number; meanAbs: number
                     saturatedFraction: number }
      injected: number; warmupSteps: number
      shuffle: ShuffleReport | null
      tickMs: number
      companion?: {
        commands: Commands
        components: Record<string, ComponentSplit>
        pools: Record<string, { mean: number | null; count: number }>
        tickMs: number
      } | null
    }
  | { type: 'benchProgress'; id: number; pure: boolean
      elapsedS: number; timeoutS: number }
  | { type: 'benchResult'; id: number; challenge: ClientChallengeId
      seed: number; rows: BenchResultRow[] }
  | { type: 'error'; context: string; message: string }
