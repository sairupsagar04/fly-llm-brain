# Fly-LLM-Brain — Playtest Report, 28 Dec 2026 (18:25–18:30 IST)

Live build tested: https://fly-llm-brain.vercel.app/ (Vercel frontend,
root `frontend/`) → Render backend `fly-llm-brain-api.onrender.com`
(Free, sleeps on idle) → Inferway free-lane LLM
`qwen/qwen4-35b-a3b-uncensored`, key in Render env only.
Brain: real FlyWire FAFB v783 subcircuit, 1,447 neurons / 23,324 edges,
CC BY-NC 4.0, synthetic only as labelled fallback.
Shipped earlier today: Phase 0+1 shake fix `ea15ff8`, Vercel config
`386c645`, hosted Inferway path `60da7e9`. This report is a working
file; not committed (3-commit daily budget already spent).

Method: ~5 minutes of directed live play — connect, watch state
cycling, pause/resume, 5× speed, Drop food, Sun low, Looming, Reflex
Baseline, Spiking, place food/obstacle/threat, Explain, Run scenario,
Fly-Eye POV, Orbit, DevMeter (`?dev=1`). Console errors remain
**unverified**: DevTools records are not exposed to the test browser;
the likely console noise is cold-start WebSocket/fetch failures while
Render wakes. Mobile is **untested**.

---

## 1. Verdict scorecard

| Area | Score | One-line verdict |
|---|---|---|
| Honesty / provenance | 8/10 | Real FlyWire data, labelled fallback, provenance on LLM text — but status labels contradict each other in places (§4). |
| Connection / hosting | 7/10 | Warm connect is fast and the hosted stack works laptop-off; cold start and reconnect flash remain. |
| Core loop / liveness | 7/10 | State cycles, bars move, pause/5× clean. It feels alive. |
| Brain causality | **2/10** | Stimuli do not reliably cause behaviour. This is the product's central claim and it currently fails playtest. |
| Mode switching | **3/10** | Spiking/Reflex zero the motors; Reflex did not recover; labels disagree with backend mode. |
| LLM usefulness | **3/10** | Real text with provenance, but it contradicts the sim state it claims to explain and invents sensor values. |
| Placement UX | **2/10** | No ghost, no confirmation, no log, unpredictable raycast, invisible threat. |
| Performance | 5/10 | 27–51 FPS on the test machine; frame p95 up to 52.3 ms. Playable, not smooth, not 60. |
| Graphics realism | **3/10** | Flat green terrain, cone grass, lollipop trees, gradient sky. Still reads 2008. |
| HUD / telemetry | 6/10 | DevMeter is genuinely useful; dock occludes ground, right-panel text tiny, labels overlap. |

Overall: **a working, honest demo shell around a brain that does not
yet demonstrably steer.** The infrastructure story (hosted, real data,
real LLM, labelled fallbacks) is ahead of the simulation story. Fix
causality before graphics; a prettier fly that ignores looming is a
worse demo than an ugly fly that escapes.

---

## 2. What works (keep, do not regress)

- **Fast warm connect.** LIVE CONNECTOME + LLM OK inside the first
  minute on a warm backend; cold Render wake (~50 s) is the known
  exception, not the norm in this session.
- **Core loop is alive.** State cycling (CRUISING / FORAGING /
  AVOIDING / …), sensor and motor bars move continuously, tick
  advances, connectome pathways render.
- **Real provenance everywhere it matters.** FlyWire FAFB v783,
  1,447 / 23,324, CC BY-NC attribution visible; LLM output carries
  model provenance.
- **Pause is clean.** Tick froze at 1154 for 4 s; resume produced no
  pose jump. The Phase 1 interpolation buffer (`ea15ff8`) is doing
  its job here — staircase pose delta measured 0.111 m → 0.033 m in
  the shipped fix.
- **5× speed works** without obvious instability.
- **Drop food (button) is causal:** ODOR 0.09 → 0.19/0.20, state
  FORAGING. Note the contrast with *placed* food (§3.1) — the button
  path works, the placement path does not.
- **Sun low is causal:** shadows lengthen, LIGHT drops to 0.15.
- **Explain / Run return real LLM text** with provenance — no fake
  latency, no template masquerading as model output. (Accuracy is a
  separate problem, §3.3.)
- **DevMeter is useful:** FPS, frame p95, buffer depth, seq,
  `?dev=1` / backquote toggle. This is the right instrumentation
  surface; it needs tick_ms added (§5).

---

## 3. What's bad, by severity, with evidence

### HIGH

#### 3.1 Stimuli are not causal — the fly ignores the world

This is the worst finding because it negates the premise.

- **Looming:** sensor reached **0.55**, ESCAPE stayed **0.00**, no
  escape behaviour, stimulus decayed. A looming detector that does
  not trigger escape is decoration. Consistent with the audit
  measurement: looming = 1.0 → escape readout **0.026** before
  calibration (UPGRADE_PLAN §0). Phase 1 persistence did not fix
  steering; odor-left vs odor-right turn is still side-blind
  (**+0.025 vs +0.035**, same sign, right-biased).
- **Reflex Baseline:** looming sensor **0.00**, all motors **0**.
  The baseline that exists to prove "reflexes work without the
  connectome" demonstrates nothing.
- **Placed food:** ODOR *fell* after placement, fly turned **away**,
  no approach, no event-log entry. Compare Drop-food button:
  ODOR 0.09 → 0.19/0.20 and FORAGING. Two food paths, opposite
  results — placement is broken or placed at an unpredictable point.
- **Placed obstacle:** floating log, PROX **0** — the obstacle exists
  visually but the proximity channel never sees it.
- **Placed threat:** invisible in scene; ODOR collapsed after
  placement. The user cannot tell what they did or where.
- **Placement UX generally:** no ghost preview, no confirmation, no
  log line, raycast target unpredictable. Every placement in this
  session was a guess followed by silence.

Root cause is layered: (a) decoder readout is noise-scale
(2+2 turn neurons vs 141 flight neurons, max-per-action — audit §0),
so even correct sensory input produces ~0.03-scale commands that
body-physics hand rules overwhelm; (b) placed-object → sensory
channel wiring is evidently incomplete (PROX 0, ODOR falling);
(c) placement interaction gives no feedback, so failures are
invisible. All three must be fixed; fixing only the decoder still
leaves placed obstacles invisible to PROX.

#### 3.2 Mode switching zeroes the motors

- Switching to **Spiking**: all motors and pathways went to **0**;
  recovered after ~**6 s**.
- Switching to **Reflex**: all motors/pathways **0**; **did not
  recover** within the observation window.
- **Label mismatch:** UI mode read `reflex_baseline` while backend
  reported `connectome_spiking`. The UI and backend disagree about
  what is running — an honesty bug, not just a UX bug.
- A mode switch that flatlines the fly for 6 s (or permanently)
  reads as a crash. If state must re-warm, the UI must say
  "re-warming, ~6 s" and motors should hold last command or decay
  gracefully, never hard-zero without explanation.

#### 3.3 The LLM contradicts the simulation it explains

- **Explain (23.9 s):** claimed **all six sensors were 0.00** while
  the panel simultaneously showed **8 sensors** with ODOR **0.07**,
  GROUND **0.11**, LIGHT **0.15**. Wrong count, wrong values.
- **Run scenario (15.5 s):** invented vision **0.80** / olfaction
  **0.85**, then concluded motors were zero. Fabricated inputs,
  confident conclusion.
- Earlier live latency was **32.7 s**. At 15–33 s per call, wrong
  answers are expensive wrong answers.
- **Rendering:** raw markdown shown literally, model name duplicated,
  raw API URL in the panel heading, no elapsed timer, no streaming.
  A 24 s wait with no progress indicator reads as a hang.
- The translator contract (LLM at periphery, strict schema,
  labelled fallback) is sound; the *Explain* path evidently feeds
  the model stale/zeroed/wrong-shaped state, or the model is
  summarising a payload that does not match the panel. Either way,
  Explain must be grounded: pass the exact panel values, constrain
  output to those values, and validate numbers in the reply against
  the snapshot (reject/regenerate or flag on mismatch). An explainer
  that invents sensor readings is worse than no explainer — it
  actively teaches the user false facts about their own sim.

### MEDIUM

- **Contradictory status:** LIVE CONNECTOME pill coexists with
  "No pathways yet — browser fallback". One of them is lying; the
  user cannot know which. (Same family as the earlier stale
  "LLM … not connected" heading beside an IDLE/OK pill, and
  "Outdoor mock simulation started" retained in the log after live
  connect.)
- **Tick vs seq desync:** 1154/1149, then 1904/2100, and after reset
  19/3180. If seq is server sequence and tick is client/sim tick,
  the UI must label them as such or reconcile; unexplained divergence
  of ~200 (and 3,161 post-reset) looks like data loss.
- **State pill flapping:** rapid state changes make the pill
  unreadable as a status; needs hysteresis/minimum dwell in display
  (not necessarily in sim).
- **Auto-Explain logged 3× for 1 click.** Duplicate log entries
  destroy trust in the log as evidence.
- **Unlogged actions:** placements, mode switches, and camera
  changes produce no log lines. The log records state transitions
  but not user intent — backwards for debugging causality.
- **Reset is partial:** keeps placed objects, log, LLM output, and
  sun position. No clear-all. "Reset" that keeps the world is a
  mislabel; either full reset or rename to "reset fly".
- **Performance:** **27–51 FPS**, frame avg **19.6–34.9 ms**, p95
  **28.6–52.3 ms**, spike **145.7 ms**. Pose age **8–214 ms**,
  interpolation buffer depth **1–3** with extrapolation occurring —
  buffer starvation on a hosted 18 Hz tick over WAN is expected,
  but extrapolation should be visible in DevMeter as a first-class
  warning, and buffer target should adapt to measured jitter.
  No `tick_ms` in DevMeter despite `/health` now exposing it.
- **Fly readability:** wings barely visible in flight; contact shadow
  is a detached ellipse that reads as a separate object, not
  grounding. The Phase 1 wing-blur sector helps strobing but the
  wing is now close to invisible at normal camera distance.

### LOW

- **Scene:** flat green terrain, cone grass tufts, lollipop trees
  (sphere on cylinder), gradient sky. No textures, no PBR, no
  normal detail — the ten-layer gap (§6) is essentially untouched.
- **Fly-Eye POV:** huge sightline fan dominates the view; no
  compound-eye effect (faceting/ommatidia), so "fly-eye" is a label,
  not a perception model. Tree clipping visible.
- **Orbit camera:** zoom loses the fly; no control hints. A
  "refocus fly" affordance and one-line hints would fix most of it.
- **Bottom dock:** ~40% of width, 6 rows, occludes ground plane —
  the exact region where placed objects and shadow live.
- **Right panel:** text tiny at normal zoom; connectome node labels
  overlap; only the FLIGHT motor node is drawn (turn/escape/climb
  nodes absent, reinforcing the false impression flight is the only
  output); duplicate pathway rows.
- **Stuck red Looming outline** persists after stimulus decay —
  alarm state with no alarm.
- **Training box is dead in Live mode:** ep 1 / gen 0 / reward −17.5,
  frozen. Dead telemetry in a live demo invites "is it broken?"
  Either hide in Live, label "browser MLP only — inactive", or wire
  it. Frozen numbers are worse than absent numbers.

---

## 4. Honesty / label fixes (cheap, do with the next commit)

1. Single source of truth for status: pill, pathways panel, LLM
   heading, and event log must derive from one state object.
   "LIVE CONNECTOME" + "browser fallback" must be impossible.
2. Mode label = backend-reported mode, always. UI intent and backend
   state shown separately during transitions ("switching to
   spiking… backend: connectome_rate").
3. Clear or annotate stale log lines on live connect
   ("Outdoor mock simulation started" → superseded by live session
   marker with timestamp).
4. Reset semantics labelled honestly; add Clear objects.
5. Training box hidden or explicitly inactive in Live mode.
6. LLM heading: provider + model once, no raw API URL, no duplicated
   model name. Provenance line keeps full detail.
7. Decoder filtering already labelled
   `interface_lowpass_deadband_not_biology` — keep that standard;
   apply the same explicitness to calibration gains when Phase 2
   lands ("interface gain ×15, not biology").
8. Tick/seq labelled with units/origin in DevMeter, or reconciled.

None of these need new data or research. They are the difference
between "honest demo" and "demo that claims honesty".

---

## 5. Performance budget vs measured

Budget from UPGRADE_PLAN §5 (RTX 3050, 1080p, Balanced): 60 FPS,
<120 draw calls, <1.5 M triangles, shadow 2048, adaptive DPR.

Measured this session (hosted, test browser): 27–51 FPS, frame avg
19.6–34.9 ms, p95 28.6–52.3 ms, spike 145.7 ms, pose age 8–214 ms,
buffer 1–3 extrapolating.

Gap analysis:
- Even the best observed FPS (51) is under the 60 target, and p95
  frame time (52.3 ms) is ~3× the 16.7 ms budget. Before adding
  *any* graphics layers, profile where frame time goes: scene
  render, HUD/React re-render per tick, pathways SVG/canvas, or
  main-thread WS handling. Adding instanced grass + post chain to a
  30 FPS baseline without profiling will produce a beautiful 18 FPS.
- HUD updates at tick rate (18 Hz) plus DevMeter must not re-render
  the whole panel tree; write-on-change (as done in Space Blaster)
  applies here.
- Interpolation buffer: target depth should adapt to WAN jitter
  (pose age already swings 8–214 ms); fixed ~100 ms render-behind
  starves on hosted. Show extrapolation count in DevMeter.
- Add `tick_ms` (server) and WS RTT estimate to DevMeter so
  client vs server vs network blame is separable in one glance.
- Acceptance gate for graphics phases: Balanced holds ≥55 FPS p95
  frame ≤20 ms on Arc's RTX 3050 in the meadow wide shot, or the
  layer does not ship at that quality setting.

---

## 6. Graphics ten-layer gap

Against UPGRADE_PLAN §5, current state per layer:

| # | Layer | State | Evidence |
|---|---|---|---|
| 1 | Geometry | ✗ | Flat terrain, cone grass, lollipop trees, procedural sphere fly. |
| 2 | PBR materials | ✗ | Flat colours, no roughness/metalness maps. |
| 3 | Normal maps | ✗ | None anywhere. |
| 4 | Instancing | ~ | Some instancing exists (grass tufts/blooms) at toy counts (800/140), not 30–60k blades. |
| 5 | Atmosphere | ~ | Gradient sky + fog; no physical sky, sun disc, height fog, tree line. Sun-low shadow response works. |
| 6 | Shadows | ~ | 2048 texel-snapped shadow following fly shipped in Phase 1; contact shadow still a detached ellipse. |
| 7 | Ambient/GI | ✗ | Hemisphere/ambient only; no PMREM env, no SSAO. |
| 8 | Reflections | ✗ | Wings/eyes/food have no env reflection; wings barely visible. |
| 9 | Particles | ~ | Odor plume + pollen exist; no wing vortices, dust, soft sprites. |
| 10 | Bloom/post | ✗ | No ACES, bloom, SMAA, DOF. |

Score: **0 full, 4 partial, 6 absent.** Graphics phases (plan
Phase 4–5) remain correctly sequenced *after* causality (Phase 2).
Do not pull graphics forward to compensate for §3.1 — reviewers and
recruiters will press Looming within a minute.

Fly-Eye POV deserves a specific note: it is currently a camera
position, not a perception visualisation. Minimum viable honesty:
label it "POV camera" until faceting/ommatidia shader + sightline
fan toggle exist; the fan must default off in POV.

---

## 7. Root-cause mapping to UPGRADE_PLAN phases

| Finding | Plan phase | Status |
|---|---|---|
| Shake / staircase pose | Phase 1 | **Shipped** `ea15ff8`; pause/resume clean in playtest. Residual: buffer starvation on WAN (§5). |
| Brain barely steers, side-blind odor (+0.025/+0.035), looming escape 0.026 | Phase 2 | **Not done.** Playtest §3.1 is this finding, live. Population decoder + calibration + sensitivity CI is the fix. |
| Placed objects not sensed (PROX 0, ODOR falls, invisible threat) | Not explicitly in plan | **New.** Sensory wiring for placed objects + placement UX must be added to Phase 2 scope; decoder fix alone does not cover it. |
| Mode switch zeroes motors, label mismatch | Not in plan | **New.** State handover/re-warm UX + single-source mode label. |
| LLM contradicts sim, invented values, 15–33 s, no streaming | Phase 3 | Plan assumed local Ollama verification; hosted Inferway path shipped instead (`60da7e9`). Grounding/validation + streaming + elapsed timer still owed. |
| Hosted live (Vercel + Render + Inferway) | Plan risk item | **Done** 28 Dec; pills verified LIVE / INFERWAY FREE LANE; real LLM call succeeded (32.7 s first, 15.5–23.9 s in playtest). |
| Graphics layers 1–10 | Phase 4–5 | Untouched except shadow snap (Phase 1). Correctly deferred. |
| Bigger balanced re-extract 4–6k neurons | Phase 6 | Optional; only after Phase 2 proves decoder approach on current extract. |
| Console errors | — | Unverified (DevTools not exposed). Likely cold-start WS/fetch failures; needs Arc's console screenshot. |
| Mobile | — | Untested. Dock occlusion + tiny panel text predict poor small-screen behaviour. |

---

## 8. Prioritised fix list — next 5, in order

### Fix 1 — Make stimuli causal (Phase 2 core + placement sensing)
Population decoder with per-action calibration (turn/escape gains
measured on the extract, labelled interface gain), bilateral
difference channels, placed-object sensory wiring (food→odor plume
source, obstacle→PROX/vision rays, threat→looming + visible mesh),
placement ghost + confirmation + log line.
**Acceptance:** sensitivity suite in CI — odor-left vs odor-right
produce opposite-sign turn; looming = 1 → escape > 0.3; obstacle
left → turn right (away). Live: press Looming, fly escapes within
1 s, ESCAPE bar > 0.3; place food, ODOR rises and fly approaches;
place obstacle ahead, PROX > 0 and fly turns away; every placement
logs one line with coordinates. Side-blind +0.025/+0.035 result is
replaced by a published sensitivity table.

### Fix 2 — Mode switching without flatline
Preserve or gracefully decay motor commands across mode switch;
re-warm state shown with countdown; Reflex Baseline actually
produces reflex output (looming → escape) or is removed; UI mode
label always equals backend-reported mode.
**Acceptance:** switch Rate → Spiking → Reflex → Rate live; motors
never hard-zero for >1 s without an on-screen re-warming indicator;
labels match backend at all times; Reflex looming test escapes.

### Fix 3 — Ground the LLM explainer
Explain receives the exact panel snapshot (8 sensors, real values,
real motors, state, tick); reply numbers validated against snapshot,
mismatch flagged/regenerated; markdown rendered; elapsed timer +
streaming or progress state; heading cleaned (no raw URL, no
duplicated model).
**Acceptance:** Explain during ODOR 0.07 / LIGHT 0.15 never claims
0.00 or six sensors; scenario never invents 0.80/0.85 inputs —
injected modalities shown separately from measured sensors;
user sees elapsed seconds while waiting.

### Fix 4 — One truth for status, log, and reset
Single status source (§4 items 1–5, 8); log user actions
(placement/mode/camera) once each; dedupe auto-Explain; state-pill
display hysteresis; full Reset + Clear objects; Training box hidden
or labelled inactive in Live; stuck Looming outline clears on decay.
**Acceptance:** no screenshot can show LIVE + browser-fallback
simultaneously; one click = one log line; Reset returns tick, world,
log, LLM, and sun to initial state (or is renamed); seq/tick
relationship explained in DevMeter.

### Fix 5 — Performance profile, then budget gate
Profile frame time (render vs HUD vs WS), write-on-change HUD
updates, adaptive interpolation buffer with extrapolation counter,
`tick_ms` + RTT in DevMeter, wing visibility + contact-shadow
grounding fix.
**Acceptance:** ≥55 FPS sustained, p95 frame ≤20 ms, no spike
>50 ms in a 60 s meadow session on Arc's RTX 3050; DevMeter shows
tick_ms, pose age, buffer depth, extrapolation count; wings visible
at chase-cam distance; shadow touches the fly.

Graphics layers 1–4 (plan Phase 4) start only after Fixes 1–2 pass
acceptance. That ordering is the whole point of this report.

---

## 9. What not to do

- Do not add graphics layers to outrun the causality problem.
- Do not tune hand-rule body physics to *simulate* escape/approach
  and call it connectome behaviour. If a behaviour is hand-ruled,
  label it hand-ruled in UI and README, as decoder filtering already
  is. The demo's value is that the brain is real; faking its outputs
  spends that value.
- Do not ship Explain without grounding validation; a confident
  wrong explainer is a liability in front of any technical reviewer.
- Do not claim console-clean or mobile-ready; both are unverified.
- Do not exceed 1–3 commits/day; this report itself is uncommitted
  for that reason.
