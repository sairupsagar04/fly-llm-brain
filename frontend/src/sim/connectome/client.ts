/**
 * Main-thread client for the browser connectome worker.
 *
 * The worker owns the rate sim; this module owns its lifecycle,
 * the main-thread pack copy (graph/inspect), the latest activation
 * vector (mutable ref, read by the WebGL graph at frame rate —
 * never React state), and one-shot bench workers for the pure vs
 * interface challenge comparison.
 */
import type { Obstacle } from '../engine'
import type { NeuronInspect } from '../lab'
import {
  buildOutgoing, neuronMeta,
  type ConnectomePack, type PackManifest,
} from './pack'
import type {
  BenchResultRow, WorkerIn, WorkerOut,
} from './protocol'
import type { Channels } from './rateSim'
import type { ClientChallengeId } from './world'

export type WorkerStatus = 'off' | 'loading' | 'ready' | 'error'
export type TickResult = Extract<WorkerOut, { type: 'tickResult' }>

export interface WorkerLive {
  status: WorkerStatus
  error: string | null
  manifest: PackManifest | null
  pack: ConnectomePack | null
  loadMs: number | null
  /** Latest activation vector (Float32 copy from the worker). */
  activations: Float32Array | null
  lastResult: TickResult | null
  tickInFlight: boolean
}

export const workerLiveRef: WorkerLive = {
  status: 'off', error: null, manifest: null, pack: null,
  loadMs: null, activations: null, lastResult: null,
  tickInFlight: false,
}

let worker: Worker | null = null
let statusListener: ((s: WorkerStatus, error: string | null) => void)
  | null = null
let tickListener: ((r: TickResult) => void) | null = null
let outgoingCache: ReturnType<typeof buildOutgoing> | null = null

const base = () => {
  const b = import.meta.env.BASE_URL || '/'
  return b.endsWith('/') ? b : `${b}/`
}

function setStatus(status: WorkerStatus, error: string | null = null) {
  workerLiveRef.status = status
  workerLiveRef.error = error
  statusListener?.(status, error)
}

function spawnWorker(): Worker {
  return new Worker(
    new URL('../../workers/connectomeWorker.ts', import.meta.url),
    { type: 'module' })
}

function handleReady(msg: Extract<WorkerOut, { type: 'ready' }>): void {
  const indexById = new Map<string, number>()
  for (let i = 0; i < msg.ids.length; i++) {
    indexById.set(String(msg.ids[i]), i)
  }
  workerLiveRef.manifest = msg.manifest
  workerLiveRef.loadMs = msg.loadMs
  workerLiveRef.pack = {
    manifest: msg.manifest,
    n: msg.manifest.neurons, edges: msg.manifest.edges,
    indptr: msg.indptr, indices: msg.indices, counts: msg.counts,
    denom: msg.denom, ids: msg.ids, codes: msg.codes,
    nameIdx: msg.nameIdx, names: msg.names, indexById,
  }
  outgoingCache = null
  setStatus('ready')
}

/** Start (once) the live connectome worker. Safe to call on every
 *  render path that needs it; subsequent calls only re-register
 *  the status listener and replay the current status. */
export function startConnectomeWorker(
  onStatus: (s: WorkerStatus, error: string | null) => void,
): void {
  statusListener = onStatus
  if (worker) {
    onStatus(workerLiveRef.status, workerLiveRef.error)
    return
  }
  try {
    worker = spawnWorker()
  } catch (err) {
    setStatus('error',
      err instanceof Error ? err.message : 'worker unavailable')
    return
  }
  setStatus('loading')
  worker.onmessage = (e: MessageEvent<WorkerOut>) => {
    const msg = e.data
    if (msg.type === 'ready') handleReady(msg)
    else if (msg.type === 'tickResult') {
      workerLiveRef.tickInFlight = false
      workerLiveRef.activations = msg.activations
      workerLiveRef.lastResult = msg
      tickListener?.(msg)
    } else if (msg.type === 'error') {
      workerLiveRef.tickInFlight = false
      if (workerLiveRef.status !== 'ready') {
        setStatus('error', `${msg.context}: ${msg.message}`)
      } else {
        // Tick-level error after ready: surface, keep the last
        // good result; the driver falls back if ticks stop.
        workerLiveRef.error = `${msg.context}: ${msg.message}`
        statusListener?.(workerLiveRef.status, workerLiveRef.error)
      }
    }
  }
  worker.onerror = (e) => {
    workerLiveRef.tickInFlight = false
    setStatus('error', e.message || 'connectome worker crashed')
  }
  const init: WorkerIn = {
    type: 'init',
    manifestUrl: `${base()}connectome/manifest.json`,
    packUrl: `${base()}connectome/malecns-csr.bin.gz.b64`,
  }
  worker.postMessage(init)
}

export function onWorkerTick(
  listener: ((r: TickResult) => void) | null,
): void {
  tickListener = listener
}

export interface TickRequest {
  seq: number
  channels: Channels
  pure: boolean
  gfCut: boolean
  silencedIds: string[]
  shuffleSeed: number | null
  resetBrain: boolean
  companionChannels?: Channels | null
}

/** Send one tick if the worker is free. Returns false when a tick
 *  is already in flight (caller accumulates dt and retries next
 *  frame — commands are never queued stale). */
export function sendWorkerTick(req: TickRequest): boolean {
  if (!worker || workerLiveRef.status !== 'ready' ||
      workerLiveRef.tickInFlight) {
    return false
  }
  workerLiveRef.tickInFlight = true
  const msg: WorkerIn = { type: 'tick', ...req }
  worker.postMessage(msg)
  return true
}

export function resetWorkerBrain(): void {
  worker?.postMessage({ type: 'reset' } satisfies WorkerIn)
}

export function getOutgoing(): ReturnType<typeof buildOutgoing> | null {
  const pack = workerLiveRef.pack
  if (!pack) return null
  if (!outgoingCache) outgoingCache = buildOutgoing(pack)
  return outgoingCache
}

/**
 * Local neuron inspect from the shipped pack + latest activations:
 * real incoming/outgoing edges (strongest by |synapse count|),
 * predicted transmitter, live activity. No backend round-trip.
 */
export function inspectLocalNeuron(
  id: string, silenced: boolean,
): NeuronInspect | null {
  const pack = workerLiveRef.pack
  const outgoing = getOutgoing()
  if (!pack || !outgoing) return null
  const idx = pack.indexById.get(String(id))
  if (idx === undefined) return null
  const meta = neuronMeta(pack, idx)
  const act = workerLiveRef.activations
  const link = (other: number, slot: number, post: number) => {
    const m = neuronMeta(pack, other)
    const d = pack.denom[post]
    return {
      id: m.id,
      label: m.name || m.modality || m.action || m.id,
      weight: d === 0 ? 0 : pack.counts[slot] / d,
      activity: act ? act[other] : null,
      transmitter: neuronMeta(pack, pack.indices[slot])
        .neurotransmitter,
      strength: Math.abs(pack.counts[slot]),
    }
  }
  const inputs: ReturnType<typeof link>[] = []
  for (let k = pack.indptr[idx]; k < pack.indptr[idx + 1]; k++) {
    inputs.push(link(pack.indices[k], k, idx))
  }
  inputs.sort((a, b) => b.strength - a.strength)
  const outputs: ReturnType<typeof link>[] = []
  for (let k = outgoing.start[idx]; k < outgoing.start[idx + 1]; k++) {
    outputs.push(link(outgoing.post[k], outgoing.slot[k],
      outgoing.post[k]))
  }
  outputs.sort((a, b) => b.strength - a.strength)
  const strip = (l: typeof inputs) =>
    l.slice(0, 24).map(({ strength: _s, ...rest }) => rest)
  return {
    id: meta.id,
    label: meta.name || meta.modality || meta.action || meta.id,
    type: [meta.role, meta.modality || meta.action, meta.side]
      .filter(Boolean).join(' · '),
    role: meta.role,
    activity: act ? act[idx] : null,
    silenced,
    inputs: strip(inputs),
    outputs: strip(outputs),
    note: `browser worker inspect · ${inputs.length} incoming / ` +
      `${outputs.length} outgoing edges in extract · transmitter ` +
      `${meta.neurotransmitter || 'unpredicted'} (consensus prediction)`,
  }
}

/**
 * Pure vs interface comparison for one seeded challenge, run in a
 * throwaway worker (loads its own pack copy) so the live fly never
 * stalls. Both rows use identical stimulus/decoder/body; only the
 * labelled interface steering terms differ.
 */
export function benchCompare(
  challenge: ClientChallengeId, seed: number,
  obstacles: Obstacle[],
  onProgress: (pure: boolean, elapsedS: number, timeoutS: number)
    => void,
): Promise<BenchResultRow[]> {
  return new Promise((resolve, reject) => {
    let benchWorker: Worker
    try {
      benchWorker = spawnWorker()
    } catch (err) {
      reject(err instanceof Error ? err : new Error(String(err)))
      return
    }
    const id = Date.now()
    const done = (fn: () => void) => {
      benchWorker.terminate()
      fn()
    }
    benchWorker.onmessage = (e: MessageEvent<WorkerOut>) => {
      const msg = e.data
      if (msg.type === 'ready') {
        const bench: WorkerIn = {
          type: 'bench', id, challenge, seed,
          obstacles, foods: [],
        }
        benchWorker.postMessage(bench)
      } else if (msg.type === 'benchProgress' && msg.id === id) {
        onProgress(msg.pure, msg.elapsedS, msg.timeoutS)
      } else if (msg.type === 'benchResult' && msg.id === id) {
        done(() => resolve(msg.rows))
      } else if (msg.type === 'error') {
        done(() => reject(new Error(`${msg.context}: ${msg.message}`)))
      }
    }
    benchWorker.onerror = (e) =>
      done(() => reject(new Error(e.message || 'bench worker crashed')))
    const init: WorkerIn = {
      type: 'init',
      manifestUrl: `${base()}connectome/manifest.json`,
      packUrl: `${base()}connectome/malecns-csr.bin.gz.b64`,
    }
    benchWorker.postMessage(init)
  })
}

const POOL_ALIASES: Record<string, string> = {
  lplc2: 'LPLC2', lc4: 'LC4', dnp01: 'DNp01', dna: 'DNa',
  orn: 'ORN', gustatory: 'gustatory', lc10: 'LC10',
}

/** Resolve a graph node id to extract neuron ids: exact id, else
 *  pool/type alias (lplc2, dnp01, orn_left, dna_right, gustatory…)
 *  matching name/modality/action, mirroring the backend's
 *  resolve_neuron_ids. Empty = unknown (never silently silenced). */
export function resolveNeuronIds(id: string): string[] {
  const pack = workerLiveRef.pack
  if (!pack) return []
  if (pack.indexById.has(String(id))) return [String(id)]
  const key = String(id).toLowerCase()
  const out: string[] = []
  for (let i = 0; i < pack.n; i++) {
    const m = neuronMeta(pack, i)
    const hit =
      (key === 'orn_left' && m.modality === 'odor_left') ||
      (key === 'orn_right' && m.modality === 'odor_right') ||
      (key === 'gustatory' && m.modality === 'gustatory') ||
      (key === 'dna_left' &&
        (m.name === 'DNa01' || m.name === 'DNa02') && m.side === 'left') ||
      (key === 'dna_right' &&
        (m.name === 'DNa01' || m.name === 'DNa02') && m.side === 'right') ||
      (key === 'lc4_left' && m.name === 'LC4' && m.side === 'left') ||
      (key === 'lc4_right' && m.name === 'LC4' && m.side === 'right') ||
      m.name === (POOL_ALIASES[key] ?? id) ||
      m.name.toLowerCase() === key ||
      m.action === key || m.modality === key
    if (hit) out.push(m.id)
  }
  return out
}
