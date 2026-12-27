import { evolveGeneration, type Env, type Genome } from './engine'

export interface EvolveResult {
  population: Genome[]; best: Genome
  bestFitness: number; meanFitness: number; successRate: number
  viaWorker: boolean
}

let worker: Worker | null = null
let pending: ((r: EvolveResult) => void) | null = null

function getWorker(): Worker | null {
  if (worker) return worker
  try {
    worker = new Worker(new URL('../workers/evoWorker.ts', import.meta.url),
                        { type: 'module' })
    worker.onmessage = (e: MessageEvent) => {
      const m = e.data
      if (m.type !== 'evolved' || !pending) return
      const resolve = pending; pending = null
      resolve({
        population: m.population.map((g: number[]) => new Float32Array(g)),
        best: new Float32Array(m.best),
        bestFitness: m.bestFitness, meanFitness: m.meanFitness,
        successRate: m.successRate, viaWorker: true,
      })
    }
    worker.onerror = () => { worker = null }
    return worker
  } catch {
    return null
  }
}

export function evolutionInFlight(): boolean { return pending !== null }

/** Run one generation in the worker; falls back to synchronous only if
 *  Workers are unavailable (result says viaWorker:false honestly). */
export function evolveAsync(pop: Genome[], env: Env, seed: number): Promise<EvolveResult> {
  const w = getWorker()
  if (!w || pending) {
    const r = evolveGeneration(pop, env, seed)
    return Promise.resolve({ ...r, viaWorker: false })
  }
  return new Promise(resolve => {
    pending = resolve
    w.postMessage({
      type: 'evolve',
      population: pop.map(g => Array.from(g)),
      env: { obstacles: env.obstacles, foods: env.foods,
             threat: null, lightOn: env.lightOn },
      seed,
    })
  })
}
