/**
 * MaleCNS extract pack: the exact CSR the Python backend loads,
 * packed for the browser worker.
 *
 * Source: data-malecns/ (7,998 neurons / 327,173 edges, CC BY 4.0)
 * via flybrain.connectome.load_connectome. Edges are stored as
 * signed synapse counts (Int16; sign from the predicted
 * neurotransmitter, exactly as the Python loader assigns it) plus
 * a per-post denominator, so weight = counts[k] / denom[post]
 * reproduces Python's normalize="post" float64 weights bit-for-bit
 * (verified for every edge when the pack was generated). No
 * Float32 weight rounding anywhere in the steering path.
 *
 * Wire format: base64(gzip(binary sections)), decoded in the
 * worker (see workers/connectomeWorker.ts). Manifest carries the
 * section offsets, code dictionaries, sha256 and attribution.
 */

export interface PackManifest {
  format: string
  format_version: number
  brain: string
  label: string
  subtitle: string
  neurons: number
  edges: number
  raw_bytes: number
  sha256: string
  pack_file: string
  sections: Record<string, { offset: number; bytes: number }>
  dictionaries: {
    role: string[]; modality: string[]; action: string[]
    side: string[]; neurotransmitter: string[]
    super_class?: string[]; cell_class?: string[]
  }
  code_fields?: string[]
  codes_per_neuron: number
  license: string
  attribution: string
  honesty: string
  gzip_bytes?: number
  b64_bytes?: number
}

export interface NeuronMeta {
  index: number
  id: string
  name: string
  role: string
  modality: string
  action: string
  side: string
  neurotransmitter: string
  /** MaleCNS annotation classes (pack v2+; '' on v1 packs). */
  superClass: string
  cellClass: string
}

/** Parsed connectome: CSR by post-synaptic row + neuron metadata. */
export interface ConnectomePack {
  manifest: PackManifest
  n: number
  edges: number
  /** CSR row starts, length n+1. Row i = incoming edges of neuron i. */
  indptr: Uint32Array
  /** Pre-synaptic neuron index per edge slot. */
  indices: Uint16Array
  /** Signed synapse count per edge slot. */
  counts: Int16Array
  /** Sum of |counts| per post row (post-normalisation denominator). */
  denom: Uint16Array
  ids: Uint32Array
  /** Code bytes per neuron (v2: role, modality, action, side, nt,
   *  super_class, cell_class; v1 packs carry the first five). */
  codes: Uint8Array
  nameIdx: Uint16Array
  names: string[]
  /** id string -> neuron index. */
  indexById: Map<string, number>
}

function section(
  buf: ArrayBuffer, manifest: PackManifest, name: string,
): { offset: number; bytes: number } {
  const s = manifest.sections[name]
  if (!s) throw new Error(`connectome pack: missing section ${name}`)
  if (s.offset < 0 || s.offset + s.bytes > buf.byteLength) {
    throw new Error(`connectome pack: section ${name} out of range`)
  }
  return s
}

/** Parse the raw (gunzipped) pack binary. Throws on any mismatch —
 *  a corrupt pack must fail loudly into the reflex fallback, never
 *  steer with silently truncated wiring. */
export function parsePack(
  buf: ArrayBuffer, manifest: PackManifest,
): ConnectomePack {
  if (manifest.format !== 'fly-llm-brain/connectome-csr') {
    throw new Error(`connectome pack: unknown format ${manifest.format}`)
  }
  if (buf.byteLength !== manifest.raw_bytes) {
    throw new Error(
      `connectome pack: ${buf.byteLength} bytes, manifest says ` +
      `${manifest.raw_bytes}`)
  }
  const n = manifest.neurons
  const edges = manifest.edges
  const view = <T extends ArrayBufferView>(
    name: string, make: (b: ArrayBuffer, o: number, l: number) => T,
    length: number,
  ): T => {
    const s = section(buf, manifest, name)
    return make(buf, s.offset, length)
  }
  const indptr = view('indptr', (b, o, l) => new Uint32Array(b, o, l), n + 1)
  const indices = view('indices', (b, o, l) => new Uint16Array(b, o, l), edges)
  const counts = view('counts', (b, o, l) => new Int16Array(b, o, l), edges)
  const denom = view('denom', (b, o, l) => new Uint16Array(b, o, l), n)
  const ids = view('ids', (b, o, l) => new Uint32Array(b, o, l), n)
  const codes = view('codes', (b, o, l) => new Uint8Array(b, o, l),
    n * manifest.codes_per_neuron)
  const nameIdx = view('name_idx', (b, o, l) => new Uint16Array(b, o, l), n)
  const nameSection = section(buf, manifest, 'names_utf8')
  const names = new TextDecoder().decode(
    new Uint8Array(buf, nameSection.offset, nameSection.bytes)).split('\n')
  if (indptr[0] !== 0 || indptr[n] !== edges) {
    throw new Error('connectome pack: CSR indptr does not span the edges')
  }
  for (let i = 0; i < n; i++) {
    if (indptr[i] > indptr[i + 1]) {
      throw new Error('connectome pack: CSR indptr not monotonic')
    }
  }
  const indexById = new Map<string, number>()
  for (let i = 0; i < n; i++) indexById.set(String(ids[i]), i)
  if (indexById.size !== n) {
    throw new Error('connectome pack: duplicate neuron ids')
  }
  return {
    manifest, n, edges, indptr, indices, counts, denom, ids, codes,
    nameIdx, names, indexById,
  }
}

export function neuronMeta(pack: ConnectomePack, i: number): NeuronMeta {
  const d = pack.manifest.dictionaries
  const c = i * pack.manifest.codes_per_neuron
  return {
    index: i,
    id: String(pack.ids[i]),
    name: pack.names[pack.nameIdx[i]] ?? '',
    role: d.role[pack.codes[c]] ?? '',
    modality: d.modality[pack.codes[c + 1]] ?? '',
    action: d.action[pack.codes[c + 2]] ?? '',
    side: d.side[pack.codes[c + 3]] ?? '',
    neurotransmitter: d.neurotransmitter[pack.codes[c + 4]] ?? '',
    superClass: pack.manifest.codes_per_neuron > 5
      ? d.super_class?.[pack.codes[c + 5]] ?? '' : '',
    cellClass: pack.manifest.codes_per_neuron > 6
      ? d.cell_class?.[pack.codes[c + 6]] ?? '' : '',
  }
}

/** Post-normalised weight of edge slot k into post row `post`.
 *  Identical float64 division to the Python loader. */
export function edgeWeight(
  pack: ConnectomePack, post: number, k: number,
): number {
  const d = pack.denom[post]
  return d === 0 ? 0 : pack.counts[k] / d
}

/** Outgoing adjacency (pre -> [post, slot]) built once, on demand.
 *  Used by the neuron graph / inspect; never in the tick loop. */
export function buildOutgoing(
  pack: ConnectomePack,
): { post: Uint16Array; slot: Uint32Array; start: Uint32Array } {
  const start = new Uint32Array(pack.n + 1)
  for (let k = 0; k < pack.edges; k++) start[pack.indices[k] + 1]++
  for (let i = 0; i < pack.n; i++) start[i + 1] += start[i]
  const post = new Uint16Array(pack.edges)
  const slot = new Uint32Array(pack.edges)
  const cursor = new Uint32Array(start.subarray(0, pack.n))
  for (let p = 0; p < pack.n; p++) {
    for (let k = pack.indptr[p]; k < pack.indptr[p + 1]; k++) {
      const at = cursor[pack.indices[k]]++
      post[at] = p
      slot[at] = k
    }
  }
  return { post, slot, start }
}

export interface Neighbourhood {
  /** Neuron indices shown, centre first. */
  nodes: number[]
  /** Edges among shown nodes: [pre, post, slot]. */
  edges: [number, number, number][]
  /** True when the cap cut real neighbours (labelled in the UI). */
  truncated: boolean
  totalNeighbours: number
}

/**
 * k-hop neighbourhood of a centre neuron (incoming + outgoing),
 * capped by strongest |count| so the graph stays readable. The cap
 * is reported, never silent: `truncated` + `totalNeighbours`.
 */
export function neighbourhood(
  pack: ConnectomePack,
  outgoing: ReturnType<typeof buildOutgoing>,
  centre: number, hops: number, cap = 260,
): Neighbourhood {
  const seen = new Set<number>([centre])
  let frontier = [centre]
  let truncated = false
  let totalNeighbours = 0
  for (let hop = 0; hop < hops; hop++) {
    const cand = new Map<number, number>() // neuron -> strongest |count|
    const offer = (idx: number, strength: number) => {
      if (seen.has(idx)) return
      cand.set(idx, Math.max(cand.get(idx) ?? 0, strength))
    }
    for (const node of frontier) {
      for (let k = pack.indptr[node]; k < pack.indptr[node + 1]; k++) {
        offer(pack.indices[k], Math.abs(pack.counts[k]))
      }
      for (let k = outgoing.start[node];
           k < outgoing.start[node + 1]; k++) {
        offer(outgoing.post[k], Math.abs(pack.counts[outgoing.slot[k]]))
      }
    }
    totalNeighbours += cand.size
    const sorted = [...cand.entries()].sort((a, b) => b[1] - a[1])
    const room = Math.max(0, cap - seen.size)
    if (sorted.length > room) truncated = true
    frontier = sorted.slice(0, room).map(([idx]) => idx)
    for (const idx of frontier) seen.add(idx)
    if (frontier.length === 0) break
  }
  const nodes = [centre, ...[...seen].filter(i => i !== centre)]
  const edges: [number, number, number][] = []
  for (const post of nodes) {
    for (let k = pack.indptr[post]; k < pack.indptr[post + 1]; k++) {
      if (seen.has(pack.indices[k])) edges.push([pack.indices[k], post, k])
    }
  }
  return { nodes, edges, truncated, totalNeighbours }
}
