#!/usr/bin/env node
/**
 * Bundle/perf budget check (docs/perf-budget.md).
 * Run after `cd frontend && npm run build`:
 *   node tools/check_bundle_budget.mjs
 * Fails (exit 1) when a chunk exceeds its gzip budget. Budgets are
 * set from the 2027-01-01 measured build with headroom; raising a
 * budget requires updating docs/perf-budget.md with the reason.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const assetsDir = join(root, 'frontend', 'dist', 'assets')

// gzip budgets in bytes, by chunk role.
export const BUDGETS = {
  mainGzip: 130_000,      // entry chunk (was 108.4 kB gzip 2027-01-01)
  sceneGzip: 300_000,     // lazy Three.js scene (was ~264 kB gzip)
  workerGzip: 60_000,     // connectome worker chunk
  cssGzip: 12_000,
  totalJsGzip: 480_000,
}

function classify(name) {
  if (name.endsWith('.css')) return 'css'
  if (/worker/i.test(name)) return 'worker'
  if (/FlyEnvironment|scene/i.test(name)) return 'scene'
  return 'other'
}

let files
try {
  files = readdirSync(assetsDir)
} catch {
  console.error('no frontend/dist/assets — run npm run build first')
  process.exit(2)
}
const rows = []
for (const name of files) {
  if (!/\.(js|css)$/.test(name)) continue
  const path = join(assetsDir, name)
  const raw = readFileSync(path)
  rows.push({
    name, bytes: statSync(path).size,
    gzip: gzipSync(raw).length, role: classify(name),
  })
}
rows.sort((a, b) => b.gzip - a.gzip)
for (const r of rows) {
  console.log(
    `${r.role.padEnd(6)} ${r.name}  ${(r.bytes / 1024).toFixed(1)} kB` +
    `  gzip ${(r.gzip / 1024).toFixed(1)} kB`)
}
// Entry = largest non-scene, non-worker JS (index-*.js by Vite).
const js = rows.filter(r => r.name.endsWith('.js'))
const entry = js.filter(r => r.role === 'other')
  .sort((a, b) => b.gzip - a.gzip)[0]
const scene = js.filter(r => r.role === 'scene')
  .sort((a, b) => b.gzip - a.gzip)[0]
const worker = js.filter(r => r.role === 'worker')
  .sort((a, b) => b.gzip - a.gzip)[0]
const css = rows.filter(r => r.role === 'css')
  .reduce((a, r) => a + r.gzip, 0)
const totalJs = js.reduce((a, r) => a + r.gzip, 0)
const checks = [
  ['main entry gzip', entry?.gzip ?? 0, BUDGETS.mainGzip],
  ['scene chunk gzip', scene?.gzip ?? 0, BUDGETS.sceneGzip],
  ['worker chunk gzip', worker?.gzip ?? 0, BUDGETS.workerGzip],
  ['css gzip', css, BUDGETS.cssGzip],
  ['total JS gzip', totalJs, BUDGETS.totalJsGzip],
]
let failed = false
for (const [label, got, budget] of checks) {
  const ok = got <= budget
  if (!ok) failed = true
  console.log(`${ok ? 'OK  ' : 'FAIL'} ${label}: ` +
    `${(got / 1024).toFixed(1)} kB / ${(budget / 1024).toFixed(0)} kB`)
}
process.exit(failed ? 1 : 0)
