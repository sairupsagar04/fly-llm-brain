import * as THREE from 'three'
import { mulberry32 } from '../../sim/engine'
import { WING_VEINS } from '../../sim/flyMorphology'

/**
 * Procedural canvas PBR textures (Phase 4 layers 2–3): albedo +
 * normal + roughness generated at runtime — zero downloads,
 * licence-clean. All seeded/deterministic. Cached singletons;
 * dispose never needed for app lifetime.
 */

function canvas(size: number) {
  const c = document.createElement('canvas')
  c.width = c.height = size
  return { c, ctx: c.getContext('2d')! }
}

function toTexture(c: HTMLCanvasElement, srgb: boolean, repeat = 1) {
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.repeat.set(repeat, repeat)
  t.anisotropy = 4
  if (srgb) t.colorSpace = THREE.SRGBColorSpace
  return t
}

/** Heightfield → tangent-space normal map (Sobel). */
function normalFromHeight(height: Float32Array, size: number, strength: number) {
  const { c, ctx } = canvas(size)
  const img = ctx.createImageData(size, size)
  const at = (x: number, y: number) =>
    height[((y + size) % size) * size + ((x + size) % size)]
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = (at(x + 1, y) - at(x - 1, y)) * strength
    const dy = (at(x, y + 1) - at(x, y - 1)) * strength
    const inv = 1 / Math.hypot(dx, dy, 1)
    const i = (y * size + x) * 4
    img.data[i] = (-dx * inv * 0.5 + 0.5) * 255
    img.data[i + 1] = (dy * inv * 0.5 + 0.5) * 255
    img.data[i + 2] = inv * 255
    img.data[i + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
  return c
}

export interface PbrSet { map: THREE.Texture; normalMap: THREE.Texture; roughnessMap: THREE.Texture }

function makePbr(
  size: number, seed: number, repeat: number,
  paint: (ctx: CanvasRenderingContext2D, rng: () => number, height: Float32Array) => void,
  normalStrength = 2,
): PbrSet {
  const rng = mulberry32(seed)
  const height = new Float32Array(size * size)
  const { c, ctx } = canvas(size)
  paint(ctx, rng, height)
  const rough = canvas(size)
  const rimg = rough.ctx.createImageData(size, size)
  for (let i = 0; i < size * size; i++) {
    const v = 200 + Math.floor(height[i] * 55)
    rimg.data[i * 4] = rimg.data[i * 4 + 1] = rimg.data[i * 4 + 2] = v
    rimg.data[i * 4 + 3] = 255
  }
  rough.ctx.putImageData(rimg, 0, 0)
  return {
    map: toTexture(c, true, repeat),
    normalMap: toTexture(normalFromHeight(height, size, normalStrength), false, repeat),
    roughnessMap: toTexture(rough.c, false, repeat),
  }
}

let groundCache: PbrSet | null = null
/** Meadow ground: mottled grass/soil speckle + blade strokes. */
export function groundTextures(): PbrSet {
  if (groundCache) return groundCache
  groundCache = makePbr(512, 4242, 26, (ctx, rng, height) => {
    ctx.fillStyle = '#5d8a4a'; ctx.fillRect(0, 0, 512, 512)
    const patches = ['#4e7a3e', '#6d9a54', '#7fae5c', '#8aa860', '#5a7040']
    for (let i = 0; i < 2600; i++) {
      ctx.fillStyle = patches[(rng() * patches.length) | 0]
      ctx.globalAlpha = 0.25 + rng() * 0.5
      const r = 4 + rng() * 22
      ctx.beginPath(); ctx.arc(rng() * 512, rng() * 512, r, 0, 6.29); ctx.fill()
    }
    ctx.globalAlpha = 1
    // soil flecks
    for (let i = 0; i < 900; i++) {
      ctx.fillStyle = rng() > 0.5 ? '#6b5a3e' : '#7a6a48'
      ctx.fillRect(rng() * 512, rng() * 512, 1 + rng() * 3, 1 + rng() * 2)
    }
    // blade strokes + height
    for (let i = 0; i < 5200; i++) {
      const x = rng() * 512, y = rng() * 512, len = 3 + rng() * 7
      ctx.strokeStyle = rng() > 0.5 ? '#86b464' : '#466e38'
      ctx.globalAlpha = 0.5 + rng() * 0.5
      ctx.beginPath(); ctx.moveTo(x, y)
      ctx.lineTo(x + (rng() - 0.5) * 3, y - len); ctx.stroke()
      height[((y | 0) % 512) * 512 + ((x | 0) % 512)] = rng()
    }
    ctx.globalAlpha = 1
    for (let i = 0; i < height.length; i++) if (!height[i]) height[i] = rng() * 0.35
  }, 1.6)
  return groundCache
}

let barkCache: PbrSet | null = null
export function barkTextures(): PbrSet {
  if (barkCache) return barkCache
  barkCache = makePbr(256, 777, 2, (ctx, rng, height) => {
    ctx.fillStyle = '#6b4e33'; ctx.fillRect(0, 0, 256, 256)
    for (let x = 0; x < 256; x++) {
      const ridge = 0.5 + 0.5 * Math.sin(x * 0.55 + Math.sin(x * 0.13) * 3)
      for (let y = 0; y < 256; y++) {
        height[y * 256 + x] = ridge * (0.7 + rng() * 0.3)
      }
      ctx.fillStyle = ridge > 0.62 ? '#7d5c3c' : ridge < 0.38 ? '#4e3823' : '#65482e'
      ctx.fillRect(x, 0, 1, 256)
    }
    for (let i = 0; i < 700; i++) {
      ctx.fillStyle = rng() > 0.5 ? '#59402a' : '#83643f'
      ctx.globalAlpha = 0.4
      ctx.fillRect(rng() * 256, rng() * 256, 1 + rng() * 2, 4 + rng() * 16)
    }
    ctx.globalAlpha = 1
  }, 3)
  return barkCache
}

let rockCache: PbrSet | null = null
export function rockTextures(): PbrSet {
  if (rockCache) return rockCache
  rockCache = makePbr(256, 1313, 1, (ctx, rng, height) => {
    ctx.fillStyle = '#8d9291'; ctx.fillRect(0, 0, 256, 256)
    for (let i = 0; i < 1500; i++) {
      const g = 118 + ((rng() * 60) | 0)
      ctx.fillStyle = `rgb(${g},${g + 4},${g})`
      ctx.globalAlpha = 0.3 + rng() * 0.5
      ctx.beginPath(); ctx.arc(rng() * 256, rng() * 256, 2 + rng() * 14, 0, 6.29); ctx.fill()
    }
    ctx.globalAlpha = 1
    for (let i = 0; i < height.length; i++) height[i] = rng()
    // cracks
    ctx.strokeStyle = '#5c605e'; ctx.lineWidth = 1
    for (let i = 0; i < 26; i++) {
      let x = rng() * 256, y = rng() * 256
      ctx.beginPath(); ctx.moveTo(x, y)
      for (let s = 0; s < 6; s++) { x += (rng() - 0.5) * 36; y += (rng() - 0.5) * 36; ctx.lineTo(x, y) }
      ctx.stroke()
    }
  }, 2.4)
  return rockCache
}

let eyeCache: { map: THREE.Texture; normalMap: THREE.Texture } | null = null
/** Compound-eye facets: hexagonal ommatidia, red gradient, dark pupils. */
export function eyeTextures() {
  if (eyeCache) return eyeCache
  const size = 256, rng = mulberry32(99)
  const { c, ctx } = canvas(size)
  const height = new Float32Array(size * size)
  ctx.fillStyle = '#7e1a28'; ctx.fillRect(0, 0, size, size)
  const r = 7, w = Math.sqrt(3) * r
  for (let row = 0; row * r * 1.5 < size + r; row++) {
    for (let col = 0; col * w < size + w; col++) {
      const cx = col * w + (row % 2 ? w / 2 : 0), cy = row * r * 1.5
      const hue = 348 + rng() * 14, li = 26 + rng() * 16
      ctx.fillStyle = `hsl(${hue},68%,${li}%)`
      ctx.beginPath()
      for (let k = 0; k < 6; k++) {
        const a = Math.PI / 3 * k + Math.PI / 6
        const px = cx + Math.cos(a) * (r - 0.7), py = cy + Math.sin(a) * (r - 0.7)
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py)
      }
      ctx.closePath(); ctx.fill()
      ctx.fillStyle = 'rgba(40,4,10,0.55)'
      ctx.beginPath(); ctx.arc(cx, cy, 1.6, 0, 6.29); ctx.fill()
      for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
        const d = Math.hypot(dx, dy) / r
        if (d <= 1) {
          const xx = ((cx + dx) | 0 + size) % size, yy = ((cy + dy) | 0 + size) % size
          height[yy * size + xx] = Math.max(height[yy * size + xx], 1 - d * d)
        }
      }
    }
  }
  eyeCache = {
    map: toTexture(c, true, 3),
    normalMap: toTexture(normalFromHeight(height, size, 2.2), false, 3),
  }
  return eyeCache
}

let abdomenCache: THREE.Texture | null = null
/** Abdomen tergite banding + speckle (v = along body). */
export function abdomenTexture(): THREE.Texture {
  if (abdomenCache) return abdomenCache
  const { c, ctx } = canvas(256)
  const rng = mulberry32(5150)
  const grad = ctx.createLinearGradient(0, 0, 0, 256)
  grad.addColorStop(0, '#9a7a4a'); grad.addColorStop(0.55, '#8a6a42'); grad.addColorStop(1, '#6e522e')
  ctx.fillStyle = grad; ctx.fillRect(0, 0, 256, 256)
  for (let i = 0; i < 6; i++) { // dark posterior band per segment
    const y = (i + 0.72) * (256 / 6)
    ctx.fillStyle = 'rgba(43,30,16,0.78)'
    ctx.fillRect(0, y, 256, 256 / 6 * 0.28)
    ctx.fillStyle = 'rgba(255,230,180,0.20)'
    ctx.fillRect(0, y - 3, 256, 3)
  }
  for (let i = 0; i < 2600; i++) {
    ctx.fillStyle = rng() > 0.5 ? 'rgba(50,36,18,0.35)' : 'rgba(230,205,160,0.28)'
    ctx.fillRect(rng() * 256, rng() * 256, 1.4, 1.4)
  }
  abdomenCache = toTexture(c, true, 1)
  abdomenCache.wrapS = abdomenCache.wrapT = THREE.ClampToEdgeWrapping
  return abdomenCache
}

let wingCache: THREE.Texture | null = null
/**
 * Wing membrane alpha+vein map. UV space: u = span/0.82,
 * v = (chord+0.16)/0.32 — FlyModel builds matching UVs.
 */
export function wingTexture(): THREE.Texture {
  if (wingCache) return wingCache
  const W = 512, H = 200
  const c = document.createElement('canvas'); c.width = W; c.height = H
  const ctx = c.getContext('2d')!
  const rng = mulberry32(808)
  const grad = ctx.createLinearGradient(0, 0, W, 0)
  grad.addColorStop(0, 'rgba(226,240,244,0.88)')
  grad.addColorStop(0.6, 'rgba(214,233,240,0.55)')
  grad.addColorStop(1, 'rgba(205,228,238,0.38)')
  ctx.fillStyle = grad; ctx.fillRect(0, 0, W, H)
  // iridescent sheen streaks
  for (let i = 0; i < 26; i++) {
    ctx.strokeStyle = `hsla(${185 + rng() * 90},70%,82%,${0.10 + rng() * 0.16})`
    ctx.lineWidth = 2 + rng() * 7
    ctx.beginPath()
    const y = rng() * H
    ctx.moveTo(rng() * W * 0.4, y); ctx.lineTo(W * (0.6 + rng() * 0.4), y + (rng() - 0.5) * 40)
    ctx.stroke()
  }
  const px = (x: number) => (x / 0.82) * W
  const py = (y: number) => (1 - (y + 0.16) / 0.32) * H
  ctx.lineCap = 'round'
  WING_VEINS.forEach((vein, i) => {
    ctx.strokeStyle = i === 0 ? 'rgba(84,62,38,0.95)' : 'rgba(96,78,52,0.82)'
    ctx.lineWidth = i === 0 ? 5 : 2.6
    ctx.beginPath()
    vein.forEach(([x, y], k) => k === 0 ? ctx.moveTo(px(x), py(y)) : ctx.lineTo(px(x), py(y)))
    ctx.stroke()
  })
  // microtrichia speckle
  for (let i = 0; i < 1500; i++) {
    ctx.fillStyle = 'rgba(120,105,80,0.25)'
    ctx.fillRect(rng() * W, rng() * H, 1.2, 1.2)
  }
  wingCache = new THREE.CanvasTexture(c)
  wingCache.colorSpace = THREE.SRGBColorSpace
  wingCache.anisotropy = 4
  return wingCache
}
