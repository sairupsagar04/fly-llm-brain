# Performance budget + measurement (2027-01-02)

## Measured build (2027-01-02, this phase)

`npm run build` + `node tools/check_bundle_budget.mjs`:

| chunk | raw | gzip (node) | budget gzip |
|---|---|---|---|
| main entry `index-*.js` | 339 kB | 106.8 kB | 127 kB |
| scene `FlyEnvironment-*.js` (lazy) | 967 kB | 259.2 kB | 293 kB |
| connectome worker | 29 kB | 10.6 kB | 59 kB |
| CSS | 31 kB | 7.0 kB | 12 kB |
| total JS | — | 389.5 kB | 469 kB |

The Three.js scene chunk is lazy-loaded (`React.lazy` in
App.tsx) so first paint/HUD does not wait for it; LabPanel and
ConnectomeMiniGraph are lazy splits from the main bundle. The
connectome pack (871 kB gzip, base64 in `public/connectome/`)
loads in the worker off the main thread. Budgets live in
`tools/check_bundle_budget.mjs`; raising one requires updating
this file with the reason.

## FPS measurement

DevMeter (FPS button / `?fps=1`) shows fps, avg/p95 frame time
and 1%-low from a rolling rAF window, plus **Copy perf sample**
exporting fps/avg/p50/p95/p99/1%-low/jank with engine, social
(second fly) state, DPR, viewport and UA. Numbers are measured
on the viewer's device only — no 60 fps claim is made for other
hardware. Adaptive DPR tiers (`sim/quality.ts`) shed pixels
under sustained low fps; the companion fly ticks at half rate
and is shed by a performance guard if worker ticks stay over
28 ms (`sim/social.ts`).

Mobile: HUD drawer + 38px touch targets shipped earlier; the
perf export is the way to report a real phone's numbers instead
of guessing from a desktop build.
