/**
 * Live neuron graph — instanced WebGL.
 *
 * Shows the k-hop neighbourhood of the selected neuron from the
 * shipped MaleCNS pack (real wiring, cap reported when truncated),
 * laid out sensory -> interneuron -> motor columns. Nodes are one
 * instanced draw (per-instance position/colour/radius from the
 * live worker activation vector); edges are line segments coloured
 * by synaptic sign; the strongest live pathway through the centre
 * neuron is highlighted. Click a node to inspect/silence it via
 * the existing LabPanel/store hooks.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { useSimStore, type GraphNode } from '../../store/useSimStore'
import { Button, Notice } from '../../ui/primitives'
import {
  getOutgoing, workerLiveRef,
} from '../../sim/connectome/client'
import {
  neighbourhood, neuronMeta,
} from '../../sim/connectome/pack'

const VERT = `
attribute vec2 aCorner;
attribute vec2 aPos;
attribute vec3 aColor;
attribute float aRadius;
attribute float aRing;
uniform vec2 uScale;
varying vec2 vCorner;
varying vec3 vColor;
varying float vRing;
void main() {
  vCorner = aCorner;
  vColor = aColor;
  vRing = aRing;
  vec2 p = aPos + aCorner * aRadius;
  gl_Position = vec4(p.x * uScale.x, p.y, 0.0, 1.0);
}`
const FRAG = `
precision mediump float;
varying vec2 vCorner;
varying vec3 vColor;
varying float vRing;
void main() {
  float d = length(vCorner);
  if (d > 1.0) discard;
  vec3 col = vColor;
  float alpha = 0.9;
  if (vRing > 0.5 && d > 0.72) { col = vec3(0.91, 0.64, 0.24); alpha = 1.0; }
  else if (d > 0.86) { col = vec3(0.84, 0.88, 0.89); alpha = 0.55; }
  gl_FragColor = vec4(col, alpha);
}`
const LINE_VERT = `
attribute vec2 aPos;
attribute vec4 aColor;
uniform vec2 uScale;
varying vec4 vColor;
void main() {
  vColor = aColor;
  gl_Position = vec4(aPos.x * uScale.x, aPos.y, 0.0, 1.0);
}`
const LINE_FRAG = `
precision mediump float;
varying vec4 vColor;
void main() { gl_FragColor = vColor; }`

function compile(
  gl: WebGLRenderingContext, type: number, src: string,
): WebGLShader | null {
  const sh = gl.createShader(type)
  if (!sh) return null
  gl.shaderSource(sh, src)
  gl.compileShader(sh)
  return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null
}
function program(
  gl: WebGLRenderingContext, vert: string, frag: string,
): WebGLProgram | null {
  const v = compile(gl, gl.VERTEX_SHADER, vert)
  const f = compile(gl, gl.FRAGMENT_SHADER, frag)
  if (!v || !f) return null
  const prog = gl.createProgram()
  if (!prog) return null
  gl.attachShader(prog, v)
  gl.attachShader(prog, f)
  gl.linkProgram(prog)
  return gl.getProgramParameter(prog, gl.LINK_STATUS) ? prog : null
}

const COL_X: Record<string, number> = {
  sensory: -0.8, interneuron: 0, motor: 0.8,
}
const hash01 = (i: number) => {
  let x = (i * 2654435761) >>> 0
  x ^= x >> 13; x = Math.imul(x, 0x5bd1e995) >>> 0
  return ((x ^ (x >> 15)) >>> 0) / 4294967296
}

export default function NeuronGraphGL() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const selected = useSimStore(s => s.selectedNeuron)
  const silenced = useSimStore(s => s.silencedNeurons)
  const workerStatus = useSimStore(s => s.workerStatus)
  const [hops, setHops] = useState<1 | 2>(1)
  const [hover, setHover] = useState<string>('')
  const [glError, setGlError] = useState<string>('')
  const pack = workerLiveRef.pack

  const centre = useMemo(() => {
    if (!pack) return -1
    const selIdx = selected ? pack.indexById.get(selected.id) : undefined
    return selIdx ?? pack.indexById.get('10001') ?? 0
  }, [pack, selected, workerStatus])

  const layout = useMemo(() => {
    if (!pack || centre < 0) return null
    const outgoing = getOutgoing()
    if (!outgoing) return null
    const hood = neighbourhood(pack, outgoing, centre, hops, 280)
    const byCol = new Map<string, number[]>()
    for (const idx of hood.nodes) {
      const role = neuronMeta(pack, idx).role
      const list = byCol.get(role) ?? []
      list.push(idx)
      byCol.set(role, list)
    }
    const pos = new Map<number, [number, number]>()
    for (const [role, list] of byCol) {
      const sorted = [...list].sort((a, b) => a - b)
      sorted.forEach((idx, i) => {
        const y = sorted.length === 1 ? 0
          : 0.92 - (i * 1.84) / (sorted.length - 1)
        pos.set(idx, [
          (COL_X[role] ?? 0) + (hash01(idx) - 0.5) * 0.16,
          y + (hash01(idx + 7919) - 0.5) * 0.03,
        ])
      })
    }
    pos.set(centre, [COL_X[neuronMeta(pack, centre).role] ?? 0,
      pos.get(centre)?.[1] ?? 0])
    return { hood, pos }
  }, [pack, centre, hops, workerStatus])

  const layoutRef = useRef(layout)
  layoutRef.current = layout
  const centreRef = useRef(centre)
  centreRef.current = centre
  const silencedRef = useRef(silenced)
  silencedRef.current = silenced

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !layoutRef.current || !pack) return
    const gl = canvas.getContext('webgl', { antialias: true })
    if (!gl) {
      setGlError('WebGL unavailable in this browser')
      return
    }
    const ext = gl.getExtension('ANGLE_instanced_arrays')
    if (!ext) {
      setGlError('instanced rendering unavailable (ANGLE_instanced_arrays)')
      return
    }
    const nodeProg = program(gl, VERT, FRAG)
    const lineProg = program(gl, LINE_VERT, LINE_FRAG)
    if (!nodeProg || !lineProg) {
      setGlError('WebGL shader compile failed')
      return
    }
    const cornerBuf = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf)
    gl.bufferData(gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW)
    const instBuf = gl.createBuffer()
    const edgeBuf = gl.createBuffer()
    const pathBuf = gl.createBuffer()
    let raf = 0
    let lastPathMs = 0
    let pathVerts = new Float32Array(0)

    const draw = () => {
      raf = requestAnimationFrame(draw)
      const lay = layoutRef.current
      if (!lay || !pack) return
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr))
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr))
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h
      }
      gl.viewport(0, 0, w, h)
      gl.clearColor(0.07, 0.09, 0.10, 1)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.enable(gl.BLEND)
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
      const scaleX = Math.min(1, h / w) * 1.0
      const act = workerLiveRef.activations
      const { hood, pos } = lay

      // --- edges (sign-coloured, strength alpha) ---
      const maxCount = Math.max(1,
        ...hood.edges.map(([, , slot]) => Math.abs(pack.counts[slot])))
      const edgeVerts = new Float32Array(hood.edges.length * 12)
      hood.edges.forEach(([pre, post, slot], i) => {
        const a = pos.get(pre)!, b = pos.get(post)!
        const strength = Math.abs(pack.counts[slot]) / maxCount
        const exc = pack.counts[slot] >= 0
        const col = exc ? [0.21, 0.77, 0.86] : [0.94, 0.46, 0.42]
        const alpha = 0.08 + strength * 0.5
        edgeVerts.set([a[0], a[1], ...col, alpha,
          b[0], b[1], ...col, alpha], i * 12)
      })
      gl.useProgram(lineProg)
      const linePos = gl.getAttribLocation(lineProg, 'aPos')
      const lineCol = gl.getAttribLocation(lineProg, 'aColor')
      gl.uniform2f(gl.getUniformLocation(lineProg, 'uScale'),
        scaleX, 1)
      gl.bindBuffer(gl.ARRAY_BUFFER, edgeBuf)
      gl.bufferData(gl.ARRAY_BUFFER, edgeVerts, gl.DYNAMIC_DRAW)
      gl.enableVertexAttribArray(linePos)
      gl.vertexAttribPointer(linePos, 2, gl.FLOAT, false, 24, 0)
      gl.enableVertexAttribArray(lineCol)
      gl.vertexAttribPointer(lineCol, 4, gl.FLOAT, false, 24, 8)
      gl.drawArrays(gl.LINES, 0, hood.edges.length * 2)

      // --- strongest live pathway through the centre (500 ms) ---
      const now = performance.now()
      if (act && now - lastPathMs > 500) {
        lastPathMs = now
        const chain: number[] = [centreRef.current]
        let cur = centreRef.current
        for (let hop = 0; hop < 3; hop++) {
          let best = -1, bestMag = 0
          const d = pack.denom[cur]
          for (let k = pack.indptr[cur]; k < pack.indptr[cur + 1]; k++) {
            const mag = Math.abs((d ? pack.counts[k] / d : 0) *
              act[pack.indices[k]])
            if (mag > bestMag) { bestMag = mag; best = pack.indices[k] }
          }
          if (best < 0 || chain.includes(best)) break
          chain.unshift(best); cur = best
        }
        cur = centreRef.current
        const outgoing = getOutgoing()
        for (let hop = 0; hop < 3 && outgoing; hop++) {
          let best = -1, bestMag = 0
          for (let k = outgoing.start[cur];
               k < outgoing.start[cur + 1]; k++) {
            const post = outgoing.post[k]
            const d = pack.denom[post]
            const mag = Math.abs(
              (d ? pack.counts[outgoing.slot[k]] / d : 0) * act[cur])
            if (mag > bestMag) { bestMag = mag; best = post }
          }
          if (best < 0 || chain.includes(best)) break
          chain.push(best); cur = best
        }
        const verts: number[] = []
        for (let i = 0; i + 1 < chain.length; i++) {
          const a = pos.get(chain[i]), b = pos.get(chain[i + 1])
          if (!a || !b) continue
          verts.push(a[0], a[1], 0.91, 0.64, 0.24, 0.95,
            b[0], b[1], 0.91, 0.64, 0.24, 0.95)
        }
        pathVerts = new Float32Array(verts)
      }
      if (pathVerts.length > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, pathBuf)
        gl.bufferData(gl.ARRAY_BUFFER, pathVerts, gl.DYNAMIC_DRAW)
        gl.enableVertexAttribArray(linePos)
        gl.vertexAttribPointer(linePos, 2, gl.FLOAT, false, 24, 0)
        gl.enableVertexAttribArray(lineCol)
        gl.vertexAttribPointer(lineCol, 4, gl.FLOAT, false, 24, 8)
        gl.lineWidth(2)
        gl.drawArrays(gl.LINES, 0, pathVerts.length / 6)
        gl.lineWidth(1)
      }

      // --- instanced nodes ---
      const n = hood.nodes.length
      const inst = new Float32Array(n * 7)
      hood.nodes.forEach((idx, i) => {
        const [x, y] = pos.get(idx)!
        const meta = neuronMeta(pack, idx)
        const v = act ? act[idx] : 0
        const mag = Math.min(1, Math.abs(v))
        const isCentre = idx === centreRef.current
        const isSilenced = !!silencedRef.current[String(pack.ids[idx])]
        const base = isSilenced ? [0.42, 0.46, 0.48]
          : v < 0 ? [0.94, 0.46, 0.42]
          : meta.role === 'motor' ? [0.91, 0.64, 0.24]
          : meta.role === 'sensory' ? [0.30, 0.76, 0.54]
          : [0.21, 0.77, 0.86]
        const bright = 0.35 + mag * 0.65
        inst.set([x, y,
          base[0] * bright, base[1] * bright, base[2] * bright,
          (isCentre ? 0.045 : 0.016 + mag * 0.02) / Math.max(scaleX, 0.4),
          isCentre ? 1 : 0], i * 7)
      })
      gl.useProgram(nodeProg)
      gl.uniform2f(gl.getUniformLocation(nodeProg, 'uScale'),
        scaleX, 1)
      const aCorner = gl.getAttribLocation(nodeProg, 'aCorner')
      gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuf)
      gl.enableVertexAttribArray(aCorner)
      gl.vertexAttribPointer(aCorner, 2, gl.FLOAT, false, 0, 0)
      ext.vertexAttribDivisorANGLE(aCorner, 0)
      gl.bindBuffer(gl.ARRAY_BUFFER, instBuf)
      gl.bufferData(gl.ARRAY_BUFFER, inst, gl.DYNAMIC_DRAW)
      const stride = 28
      const attrs: [string, number, number][] = [
        ['aPos', 2, 0], ['aColor', 3, 8], ['aRadius', 1, 20],
        ['aRing', 1, 24],
      ]
      for (const [name, size, offset] of attrs) {
        const loc = gl.getAttribLocation(nodeProg, name)
        gl.enableVertexAttribArray(loc)
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset)
        ext.vertexAttribDivisorANGLE(loc, 1)
      }
      ext.drawArraysInstancedANGLE(gl.TRIANGLE_STRIP, 0, 4, n)
      for (const [name] of attrs) {
        ext.vertexAttribDivisorANGLE(
          gl.getAttribLocation(nodeProg, name), 0)
      }
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [pack, workerStatus])

  if (!pack || !layout) {
    return (
      <Notice>
        Neuron graph loads with the browser-worker connectome pack…
      </Notice>
    )
  }
  if (glError) return <Notice tone="error">{glError}</Notice>

  const centreMeta = neuronMeta(pack, centre)
  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const scaleX = Math.min(1, rect.height / rect.width)
    const x = (((e.clientX - rect.left) / rect.width) * 2 - 1) / scaleX
    const y = -(((e.clientY - rect.top) / rect.height) * 2 - 1)
    let best = -1, bestD = 0.09
    for (const idx of layout.hood.nodes) {
      const [nx, ny] = layout.pos.get(idx)!
      const d = Math.hypot(nx - x, (ny - y) * 0.7)
      if (d < bestD) { bestD = d; best = idx }
    }
    return best
  }
  const inspectIdx = (idx: number) => {
    const meta = neuronMeta(pack, idx)
    const node: GraphNode = {
      id: meta.id,
      label: meta.name || meta.modality || meta.action || meta.id,
      column: meta.role === 'sensory' ? 'sensory'
        : meta.role === 'motor' ? 'motor' : 'pool',
      activation: workerLiveRef.activations?.[idx] ?? null,
      count: null,
      silenceable: true,
    }
    useSimStore.getState().inspectNeuron(node)
  }

  return (
    <div>
      <div className="graph-gl-wrap">
        <canvas ref={canvasRef} className="neuron-graph-gl"
          role="img"
          aria-label={`Instanced neuron graph: ${hops}-hop neighbourhood of ${centreMeta.name || centreMeta.id}, sensory to interneuron to motor columns. Click a node to inspect.`}
          onClick={e => {
            const idx = pick(e)
            if (idx >= 0) inspectIdx(idx)
          }}
          onMouseMove={e => {
            const idx = pick(e)
            if (idx >= 0) {
              const m = neuronMeta(pack, idx)
              const act = workerLiveRef.activations?.[idx]
              setHover(
                `${m.name || m.modality || m.action} · id ${m.id} · ` +
                `${m.role}${m.side ? ` ${m.side}` : ''} · ` +
                `activity ${act?.toFixed(3) ?? '—'} — click to inspect`)
            } else setHover('')
          }}
          onMouseLeave={() => setHover('')} />
        <span className="graph-col-label" style={{ left: '10%' }}>
          SENSORY
        </span>
        <span className="graph-col-label" style={{ left: '50%' }}>
          INTERNEURON
        </span>
        <span className="graph-col-label" style={{ left: '90%' }}>
          MOTOR
        </span>
      </div>
      <div className="scenario-row">
        <Button active={hops === 1} onClick={() => setHops(1)}>
          1-hop
        </Button>
        <Button active={hops === 2} onClick={() => setHops(2)}>
          2-hop
        </Button>
        <Button onClick={() => inspectIdx(centre)}>
          Inspect centre
        </Button>
      </div>
      <p className="graph-note">
        {hover || `${hops}-hop neighbourhood of ` +
          `${centreMeta.name || centreMeta.id} (id ${centreMeta.id}, ` +
          `${centreMeta.role}) · ${layout.hood.nodes.length} neurons / ` +
          `${layout.hood.edges.length} edges shown` +
          (layout.hood.truncated
            ? ` · capped from ${layout.hood.totalNeighbours} neighbours ` +
              '(strongest |synapses| kept)'
            : '') +
          ' · amber = strongest live pathway · click a node to ' +
          'inspect/silence'}
      </p>
    </div>
  )
}
