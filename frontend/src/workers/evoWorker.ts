/** Neuroevolution Web Worker: generation rollouts off the render loop.
 *  Message in:  {type:'evolve', population:number[][], env, seed}
 *  Message out: {type:'evolved', population:number[][], best:number[],
 *                bestFitness, meanFitness, successRate}
 *  Genomes cross as plain arrays (structured clone); env is plain data. */
import { evolveGeneration, type Env, type Genome } from '../sim/engine'

self.onmessage = (e: MessageEvent) => {
  const msg = e.data as {
    type: string; population: number[][]; env: Env; seed: number
  }
  if (msg.type !== 'evolve') return
  const pop = msg.population.map(g => new Float32Array(g)) as Genome[]
  const result = evolveGeneration(pop, msg.env, msg.seed)
  ;(self as unknown as Worker).postMessage({
    type: 'evolved',
    population: result.population.map(g => Array.from(g)),
    best: Array.from(result.best),
    bestFitness: result.bestFitness,
    meanFitness: result.meanFitness,
    successRate: result.successRate,
  })
}
