/**
 * Browser connectome worker: loads the MaleCNS extract pack
 * (base64 -> gzip -> CSR binary, sha256-verified against the
 * manifest), runs the rate simulation + calibrated decoder port,
 * and answers one tick per message. The fly body/world stepping
 * stays on the main thread for the live view; the bench message
 * runs whole seeded challenges in-worker (pure vs interface) on a
 * throwaway worker instance so the live tick never stalls.
 */
import {
  parsePack, type ConnectomePack, type PackManifest,
} from '../sim/connectome/pack'
import {
  RateSim, CommandFilter, decodeCalibrated, TICK_DT,
} from '../sim/connectome/rateSim'
import {
  ChallengeRun, senseWorld, channelsFromSensory, stepBody,
} from '../sim/connectome/world'
import type {
  BenchResultRow, WorkerIn, WorkerOut,
} from '../sim/connectome/protocol'

const post = (msg: WorkerOut, transfer: Transferable[] = []) =>
  (self as unknown as Worker).postMessage(msg, transfer)

let pack: ConnectomePack | null = null
let sim: RateSim | null = null
let filter = new CommandFilter()
// Second fly: independent RateSim state over the SAME pack/graph
// (social phase). Created lazily on first companion tick; shares
// shuffle/silencing/pure/gf settings with the primary so the
// comparison stays honest. Half tick rate is enforced main-side.
let companionSim: RateSim | null = null
let companionFilter = new CommandFilter()
let appliedShuffle: number | null | undefined = undefined
let appliedSilenced = ''

async function gunzip(bytes: Uint8Array): Promise<ArrayBuffer> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error(
      'DecompressionStream unavailable in this browser — ' +
      'cannot decode the connectome pack')
  }
  const stream = new Blob([bytes as BlobPart]).stream()
    .pipeThrough(new DecompressionStream('gzip'))
  return new Response(stream).arrayBuffer()
}

async function init(manifestUrl: string, packUrl: string): Promise<void> {
  const started = performance.now()
  const manifestRes = await fetch(manifestUrl)
  if (!manifestRes.ok) {
    throw new Error(`manifest fetch ${manifestRes.status}`)
  }
  const manifest = await manifestRes.json() as PackManifest
  const packRes = await fetch(packUrl)
  if (!packRes.ok) throw new Error(`pack fetch ${packRes.status}`)
  const b64 = await packRes.text()
  const binary = atob(b64.replace(/\s+/g, ''))
  const gz = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) gz[i] = binary.charCodeAt(i)
  const raw = await gunzip(gz)
  if (crypto?.subtle) {
    const digest = await crypto.subtle.digest('SHA-256', raw)
    const hex = [...new Uint8Array(digest)]
      .map(b => b.toString(16).padStart(2, '0')).join('')
    if (hex !== manifest.sha256) {
      throw new Error(
        `pack sha256 mismatch: got ${hex.slice(0, 12)}…, ` +
        `manifest ${manifest.sha256.slice(0, 12)}…`)
    }
  }
  pack = parsePack(raw, manifest)
  sim = new RateSim(pack)
  filter = new CommandFilter()
  companionSim = null
  companionFilter = new CommandFilter()
  appliedShuffle = undefined
  appliedSilenced = ''
  // Main thread gets its own copies for graph/inspect; the worker
  // keeps the originals for the tick loop.
  const indptr = new Uint32Array(pack.indptr)
  const indices = new Uint16Array(pack.indices)
  const counts = new Int16Array(pack.counts)
  const denom = new Uint16Array(pack.denom)
  const ids = new Uint32Array(pack.ids)
  const codes = new Uint8Array(pack.codes)
  const nameIdx = new Uint16Array(pack.nameIdx)
  post({
    type: 'ready', manifest, loadMs: performance.now() - started,
    indptr, indices, counts, denom, ids, codes, nameIdx,
    names: pack.names,
  }, [indptr.buffer, indices.buffer, counts.buffer, denom.buffer,
      ids.buffer, codes.buffer, nameIdx.buffer])
}

function tick(msg: Extract<WorkerIn, { type: 'tick' }>): void {
  if (!pack || !sim) throw new Error('connectome worker not ready')
  const started = performance.now()
  if (msg.resetBrain) {
    sim.reset()
    filter.reset()
  }
  if (msg.shuffleSeed !== appliedShuffle) {
    sim.setShuffle(msg.shuffleSeed)
    filter.reset()
    companionSim?.setShuffle(msg.shuffleSeed)
    companionFilter.reset()
    appliedShuffle = msg.shuffleSeed
  }
  const silencedKey = [...msg.silencedIds].sort().join(',')
  if (silencedKey !== appliedSilenced) {
    sim.setSilenced(msg.silencedIds)
    companionSim?.setSilenced(msg.silencedIds)
    appliedSilenced = silencedKey
  }
  const { injected, warmupSteps } = sim.tick(msg.channels)
  const population = sim.population()
  const populationBySide = sim.populationBySide()
  if (msg.gfCut) {
    // Server semantics: DNp01 readout zeroed pre-decoder (interface
    // terms untouched), incl. the evoked turn composite sides.
    population['escape_jump'] = 0
    populationBySide['escape_jump:left'] = 0
    populationBySide['escape_jump:right'] = 0
  }
  const { commands: commandsRaw, components } = decodeCalibrated(
    population, msg.channels, populationBySide, msg.pure)
  const commands = filter.update(commandsRaw, TICK_DT)
  const activations = new Float32Array(sim.activation)
  let companion: {
    commands: ReturnType<typeof decodeCalibrated>['commands']
    components: ReturnType<typeof decodeCalibrated>['components']
    pools: ReturnType<RateSim['poolMeans']>
    tickMs: number
  } | null = null
  if (msg.companionChannels) {
    const cStarted = performance.now()
    if (!companionSim) {
      companionSim = new RateSim(pack)
      companionFilter = new CommandFilter()
      if (appliedShuffle !== undefined && appliedShuffle !== null) {
        companionSim.setShuffle(appliedShuffle)
      }
      if (appliedSilenced) {
        companionSim.setSilenced(appliedSilenced.split(','))
      }
    }
    if (msg.resetBrain) {
      companionSim.reset()
      companionFilter.reset()
    }
    companionSim.tick(msg.companionChannels)
    const cPop = companionSim.population()
    const cSide = companionSim.populationBySide()
    if (msg.gfCut) {
      cPop['escape_jump'] = 0
      cSide['escape_jump:left'] = 0
      cSide['escape_jump:right'] = 0
    }
    const decoded = decodeCalibrated(
      cPop, msg.companionChannels, cSide, msg.pure)
    companion = {
      commands: companionFilter.update(decoded.commands, TICK_DT * 2),
      components: decoded.components,
      pools: companionSim.poolMeans(),
      tickMs: performance.now() - cStarted,
    }
  }
  post({
    type: 'tickResult', seq: msg.seq,
    commands, commandsRaw, components,
    population, populationBySide,
    pools: sim.poolMeans(),
    pathways: sim.topPathways(),
    activations,
    diagnostics: sim.diagnostics(),
    injected, warmupSteps,
    shuffle: sim.shuffle,
    tickMs: performance.now() - started,
    companion,
  }, [activations.buffer])
}

function bench(msg: Extract<WorkerIn, { type: 'bench' }>): void {
  if (!pack) throw new Error('connectome worker not ready')
  const rows: BenchResultRow[] = []
  for (const pure of [false, true]) {
    const started = performance.now()
    const benchSim = new RateSim(pack)
    const benchFilter = new CommandFilter()
    const run = new ChallengeRun(msg.challenge, msg.seed, msg.obstacles)
    const world = run.world
    let outcome = null as { success: boolean; reason: string } | null
    const maxTicks = Math.ceil(run.timeoutS / TICK_DT)
    for (let t = 0; t < maxTicks && !outcome; t++) {
      const elapsed = t * TICK_DT
      run.preTick(elapsed)
      const sensory = senseWorld(world)
      const channels = channelsFromSensory(sensory)
      benchSim.tick(channels)
      const { commands: raw } = decodeCalibrated(
        benchSim.population(), channels,
        benchSim.populationBySide(), pure)
      const commands = benchFilter.update(raw, TICK_DT)
      stepBody(world, commands, sensory, TICK_DT)
      outcome = run.postTick(elapsed + TICK_DT, commands, sensory)
      if (t % 90 === 0) {
        post({ type: 'benchProgress', id: msg.id, pure,
               elapsedS: elapsed, timeoutS: run.timeoutS })
      }
    }
    rows.push({
      pure,
      success: outcome?.success ?? false,
      reason: outcome?.reason ?? 'no outcome within timeout',
      metrics: { ...run.metrics },
      wallMs: performance.now() - started,
    })
  }
  post({ type: 'benchResult', id: msg.id,
         challenge: msg.challenge, seed: msg.seed, rows })
}

self.onmessage = (e: MessageEvent<WorkerIn>) => {
  const msg = e.data
  const run = async () => {
    try {
      if (msg.type === 'init') await init(msg.manifestUrl, msg.packUrl)
      else if (msg.type === 'tick') tick(msg)
      else if (msg.type === 'bench') bench(msg)
      else if (msg.type === 'reset') {
        sim?.reset()
        filter.reset()
        companionSim?.reset()
        companionFilter.reset()
      }
    } catch (err) {
      post({
        type: 'error', context: msg.type,
        message: err instanceof Error ? err.message : String(err),
      })
    }
  }
  void run()
}
