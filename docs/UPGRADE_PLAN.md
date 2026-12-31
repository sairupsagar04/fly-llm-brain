# Fly-LLM-Brain Upgrade Plan — audit 2026-12-28 (plan only, no code changed)

Arc's complaints: not realistic, always shaking, graphics look like 2008 Minecraft.
Asks: use the real brain, check endpoints, connect to local LLM, plan first,
Blender-like realistic graphics. Exam 29 Dec — execute after, in small slices,
1–3 commits/day.

## 0. Current-state verdict (evidence)

What is genuinely wired:
- Default brain IS the real FlyWire FAFB v783 subcircuit: 1,447 neurons /
  23,324 edges ≥5 synapses (`data-flywire/`, provenance.json with md5s,
  Zenodo 10676866), CC BY-NC 4.0, attribution in DATA_LICENSE.md + /health.
  Signs from predicted transmitters (15,256 E / 7,641 I / 427 modulatory).
  Synthetic 108-neuron `data/` is labelled fallback only.
- FastAPI bridge (`flybrain/server.py`): `GET /health`, `WS /ws` at 18 Hz.
  Frontend (`frontend/src/services/api.ts`) defaults to
  `http://localhost:8000` / `ws://localhost:8000/ws`, exponential-backoff
  reconnect, honest status pills (connected / connectome-only / mock).
- Ollama translator is event-driven only (scenario / Explain / major
  transition), background thread, strict JSON schema, labelled
  `keyword_fallback_not_llm` / `template_fallback_not_llm`. Tick loop never
  waits on the LLM. This design is correct; keep it.
- AAA tactical HUD (0d013c3/4a774a7) + 8:2 split + honesty pills: keep.

What is weak / effectively mocked in practice:
1. **The brain barely steers.** Measured 2026-12-28 on the shipped extract
   (post-normalised, gain 1.6, 12 steps, stateless):
   - cruise tonic: turn +0.022, thrust 0.229
   - odor left strong vs right strong: turn +0.033 vs +0.032 (side-blind,
     always right-biased); thrust 0.395 vs 0.738 (extraction asymmetry)
   - vision obstacle left vs right: turn +0.034 vs +0.055 (wrong sign both)
   - looming = 1: escape 0.026, turn −0.042
   Turn readout comes from 2 turn_left + 2 turn_right neurons (DNa01/02)
   vs 141 flight neurons; `motor_readout` takes max-per-action, so flight
   dominates and turn is noise-scale. Visible steering today is mostly
   body physics in `flybrain/world.py:step_body` (world-bound homing,
   cruise-altitude vy, odor-descent rule) — i.e. hand rules wearing a
   connectome badge. This is the #1 honesty/quality fix.
2. **Stateless brain per tick.** `Session.tick` re-runs `simulate_fast`
   from a=0 for 12 steps every tick (server.py:182-188). No membrane/
   activation continuity across ticks, so readouts jump with sensory
   threshold crossings instead of integrating. Spiking mode likewise
   resets every tick (60 steps from zero).
3. **Vercel build can never be "live brain".** Frontend defaults to
   localhost:8000; on Vercel that is the visitor's own machine. Without
   Arc's backend running locally it silently (but labelled) falls to the
   browser reflex/MLP mock. Production deployment itself unverified
   (b3df071 build failed; no live URL confirmed).
4. README drift: claims 1,400 grass / 260 blooms; code has 800 / 140
   (FlyEnvironment.tsx GroundCover). Fix in Phase 0.

## 1. Endpoint map (verified in code)

Backend (`python3 -m flybrain.server`, 127.0.0.1:8000):
- `GET /health` → status, connectome {source_label, neurons, edges,
  normalize, sign_counts, channel_coverage, license, attribution},
  ollama {available (10 s cache), model, host}, llm_status, tick_hz=18,
  modes. No other REST endpoints exist.
- `WS /ws` server→client 18 Hz TickPayload: tick, fly{pos,vel,rot,
  wing_speed}, sensory{vision L/C/R, looming, odor L/R, odor, ground,
  light, ray_distances[7]}, motor{left/right_turn, thrust, escape, climb,
  dive, pitch}, motor_raw, commands{turn, thrust_signed, escape, climb},
  state, mode, llm{status, prompt_summary, sensory_injection,
  interpreted_intent, active_neurons, reasoning, latency_ms, provenance},
  pathways{nodes, edges, top_motor_chain, caveat}, world{obstacles,
  foods, threat, light_on}.
- `WS /ws` client→server mutations (bounded queue 64, applied in tick
  loop only): place_food, place_obstacle{kind}, remove_obstacle,
  spawn_threat, set_light, pause, reset, set_mode
  (connectome_rate|connectome_spiking only; MLP/reflex acked as
  browser-owned), run_scenario, explain.
- Ollama: `POST {OLLAMA_HOST=http://localhost:11434}/api/generate`
  {model qwen2.5-coder:3b, stream:false, temperature 0.2, seed 42},
  `GET /api/tags` availability (3 s timeout). Env overrides OLLAMA_HOST /
  OLLAMA_MODEL. Generate timeout 60 s, one bounded retry, then labelled
  keyword fallback.
- Frontend env: VITE_API_URL (default http://localhost:8000),
  VITE_WS_URL (derived). Health poll 15 s, WS open timeout 3 s,
  reconnect backoff 1 s→15 s + jitter.
- Failure behaviour: backend down → labelled browser mock (reflex/MLP),
  LLM pill offline; Ollama down → connectome-only, no fake text;
  malformed tick → dropped by normalizePayload; queue full → mutation
  dropped. All honest; keep.
- Gaps to add: no `/api/scenario` REST (WS only), no tick sequence/
  timestamp for interpolation, no server-time in payload, no endpoint
  exposing load_report warnings (9 unreachable motor neurons, missing
  mechano/gustatory/thermo/hygro modalities) to the HUD.

Local LLM reachability check 2026-12-28: arc-orchestrator connector
models read returned HTTP 502 (laptop LiteLLM/Tailscale Serve not
running at audit time). Note connector doc now says fast-triage is
cloud Antseed and private-local is the optional Ollama alias — do not
assume fast-triage = local qwen. The fly backend talks to Ollama
directly on localhost:11434 anyway; the orchestrator is only a test
path to prove the laptop LLM is up.

## 2. Shaking — root causes, ranked (file:line)

1. **18 Hz authoritative steps rendered at 60 Hz with no interpolation.**
   App.tsx:22-27 overwrites `simRef.sim.pos/heading/pitch/roll` raw on
   each WS tick. FlyModel.tsx:27 lerps the visual pos toward that
   staircase with rate 14/s (fast enough to reproduce steps, slow enough
   to lag), heading 10/s, pitch/roll 8/s — three different time
   constants = swimming/shaking attitude. CameraRig reads the RAW
   stepped `simRef.sim.pos/heading` (FlyEnvironment.tsx:124-145), not
   the visual pose, so camera and fly disagree every tick.
2. **Stateless connectome + max-per-action decoder** (above): motor
   commands are effectively white noise around a tiny bias; step_body
   smoothing (turn accel limit, speed/vy exp filters) hides some, but
   heading integrates the noise → constant micro-wander. In mock mode
   the same role is played by saccades every 0.9–2.7 s
   (engine.ts:335-340), odor-cast zigzag sin(castPhase) (engine.ts:319),
   speed oscillation sin(t*1.3) (engine.ts:342), cruise bob sin(t*0.7).
   Real flies saccade; at this scale/damping it reads as shaking.
3. **Aliased wing/body animation.** Wing flap sin(t*(55+45*wing_speed))
   ≈ 9–16 Hz sampled at 60 fps (FlyModel.tsx:38) strobes; body bob
   sin(t*9)*0.006, leg swing sin(t*7) — all phase-locked to wall clock,
   not to flight state. Threat bob sin(t*9)*0.06 same issue.
4. **Collision push-out is positional teleport** (world.py step_body,
   engine.ts:404-418): pos += push in one tick, turnRate kicked.
   Camera clearCameraPosition can likewise jump between stop-short and
   lift-over branches frame to frame.
5. **Tick compute jitter.** Pure-Python simulate = 40.9 ms measured
   (budget 55.6 ms at 18 Hz) + pathways_payload 5.2 ms; without scipy
   installed the loop nearly saturates and sleep(max(0, dt-elapsed))
   produces uneven tick spacing. With scipy: ~1.3 ms cached. Verify
   scipy present on Arc's laptop; log tick duration in /health.
6. Minor: DPR capped 1.5, shadow map 1024 over 32 m ortho box →
   shimmering shadow edges that read as scene shake; fog/sky fine.

Fix strategy (Phase 1): timestamped ticks + client interpolation buffer
(render 80–120 ms behind, interpolate pos/heading/pitch/roll between
the two bracketing ticks; camera follows the interpolated pose);
persistent connectome state across ticks (carry activation vector,
fewer steps/tick); low-pass + deadband on decoder commands with the
filter constants shown in HUD; wing blur disc / opacity by wing_speed
instead of literal flap above ~8 Hz; collision as velocity impulse +
positional correction spread over 2–3 ticks; camera branch hysteresis.

## 3. "Real brain" — what honest upgrades look like

Keep saying exactly what it is: real FlyWire wiring (proofread synapse
counts, predicted transmitters), heuristic sensory/motor labels,
abstract rate/LIF dynamics, simulated readouts — never measured fly
behaviour. CC BY-NC attribution stays visible.

Feasible, in order of value:
1. **Persistent state + calibrated decoder** (biggest win, no new data):
   carry activations across ticks; replace max-per-action with
   population mean/percentile per action; per-action gain calibration
   measured on the extract (turn ×~15, escape ×~10) with calibration
   table committed and labelled as interface gain, not biology;
   bilateral difference channels for turn (DNa left vs right pools).
   Acceptance: odor-left vs odor-right produce opposite-sign turn;
   looming escape > 0.3; obstacle side produces turn away. Publish the
   sensitivity table in README (replace current numbers).
2. **Better extraction** (needs 852 MB feather re-download, Arc's
   laptop): raise cap to ~4–6k neurons, min_synapses 3, balance
   left/right seeds (fix odor thrust asymmetry), add gustatory/
   mechanosensory seeds if annotations support them, keep DNp01/DNa01/
   DNa02 + add descending steering pool; report unreachable count.
   scipy CSR handles 6k/150k edges easily at 18 Hz (~few ms).
   Push size: connections.csv grows; stage ≤5 MB commits.
3. **Dynamics options, labelled**: rate (default), LIF with persistent
   membrane state + axonal delay buckets (1–3 ticks by edge class —
   stated assumption), E/I gain sliders in HUD with saturation readout.
   No neuromodulation claims; monoamine edges stay flagged modulatory.
4. **Sensory realism**: optic-flow-ish vision (ray proximity derivative),
   looming τ (time-to-contact) instead of distance-only, odor plume
   already wind-stretched — add intermittency (filament puffs) so
   casting behaviour emerges from signal, not sin() script.
5. Not feasible/honest to claim: whole-brain 140k neurons in browser,
   fitted biophysics, learned behaviour from connectome alone. The
   evolved MLP stays a separate labelled mode.

## 4. Local LLM connection plan

- Contract stays: LLM = translator at periphery, never steering.
  Scenario text → strict sensory JSON → channels; readout → 2–3
  sentence summary with provenance + measured latency_ms (already real).
- Verify live on Arc's laptop (his hands, 5 min): `ollama serve`,
  `ollama pull qwen2.5-coder:3b`, start backend, `curl localhost:8000/health`
  expect llm_status=connected; run_scenario from UI, check provenance
  `ollama:qwen2.5-coder:3b` and latency; kill Ollama, confirm pill flips
  to connectome-only within 15 s health poll and no fake text appears.
- Improvements: stream tokens for Explain (perceived latency), cache
  scenario→modalities by hash, cap prompt, show model+host in HUD pill,
  optional OLLAMA_MODEL=llama3.2:3b comparison via existing
  model_compare. Keep 60 s timeout but surface pending state (exists).
- Do NOT route fly LLM through LiteLLM orchestrator aliases: direct
  localhost Ollama is lower latency and private; orchestrator only as
  an external reachability probe (502 at audit = laptop stack off).

## 5. Realistic graphics (Blender-like, in browser) — ten layers

Current scene: vertex-colour terrain (76×76), gradient sky shader,
800 cone grass tufts, 140 sphere blooms, icosahedron bushes/trees
flatShading, dodecahedron rocks, cylinder posts, procedural sphere fly.
That is the 2008-Minecraft read: flat colours, no textures, no PBR,
hard shadows, no post chain. Canvas: shadows on, dpr [1,1.5], fov 45,
fog 38–105, ambient+hemisphere+directional 1024 shadow map.
No post-processing, no environment map, no ACES tonemapping set
(R3F defaults), no textures anywhere.

Plan per layer (skills: img2threejs, blender-director, lighting,
asset-optimization, export-pipeline, hallmark, emil-design-eng;
scripts from skills NOT run without Arc approval — manual method):
1. Geometry: sculpted terrain heightfield 256×256 with erosion-ish
   noise + path/pond flattening; fly rebuilt as procedural detailed
   model (segmented abdomen with banding, faceted compound eyes via
   normal detail, veined translucent wings) or GLB authored in Blender
   by Arc/exported glTF (export-pipeline checks: scale, pivots,
   normals). Trees: branched trunk + leaf-card canopy, not icosahedra.
2. PBR materials: MeshStandard/Physical with roughness/metalness maps;
   procedural canvas textures (grass ground albedo+roughness, bark,
   rock) generated at build time — no external downloads, licence-clean.
3. Normal maps: procedural normal maps for ground, bark, rock, eye
   facets; detail normal tiling to kill flatness at close range.
4. Instancing: grass blades 30–60k instanced cross-quads with wind
   vertex shader (one draw call), flowers 1–2k, trees/bushes instanced
   with per-instance colour/rotation, rocks instanced variants.
   Counts tuned by fps meter; LOD/fade by distance.
5. Atmosphere: physical sky (drei Sky or Preetham shader) + sun disc,
   height fog, distant tree line silhouette ring, soft clouds
   (billboard puffs or shader dome) — volumetric feel without raymarch.
6. Shadows: 2048 shadow map, tight ortho box following fly (snapped
   texel grid to stop shimmer), PCFSoft, contact shadow under fly kept.
7. Ambient/GI approx: hemisphere + environment map (PMREM from sky /
   RoomEnvironment-style generated env), SSAO (post) for grounding.
8. Reflections: envMap on wings/eyes/food droplet (physical material,
   transmission for droplet), pond disc with env reflection if added.
9. Particles: pollen (exists, upgrade to soft sprites), odor plume
   (exists), wing-tip vortices in escape, dust motes in light shaft.
10. Bloom/post: @react-three/postprocessing EffectComposer — ACES
    tonemapping, bloom (threshold high, subtle), vignette (replace CSS
    threat vignette interaction carefully), SMAA/FXAA, optional DOF in
    POV only. Quality toggle: Cinematic / Balanced / Performance.

Performance budget (RTX 3050 6 GB laptop, browser, 1080p):
60 fps target Balanced; draw calls < 120; triangles < 1.5 M;
grass instanced ≤60k blades; shadow 2048; post chain ≤3 passes at
half res for bloom/SSAO; DPR adaptive 1–1.75 by fps; bundle: three
already ~600 kB gz class — postprocessing adds ~80–120 kB gz, textures
procedural (0 download) or ≤2 MB GLB staged in ≤5 MB pushes.
Verify: fps + frame-time HUD (dev toggle), screenshots per layer
(?layer=N pattern already exists), Arc visual verdict — screenshots
from VM have failed before (WebGL policy), plan for his screenshots.

HUD identity: keep AAA tactical HUD; hallmark/emil pass only for
motion tokens + telemetry legibility, not a redesign.

## 6. Sequenced phases (after 29 Dec exam; 1–3 commits/day)

Phase 0 — truth + instrumentation (1 commit): README counts/numbers
fixed, /health adds tick_ms + load warnings, HUD shows backend mode +
model/host, fps/frame-time dev meter. Verify: health curl, tests green.
Phase 1 — kill the shake (1–2 commits): tick timestamps + interpolation
buffer, camera follows interpolated pose, persistent connectome state,
decoder low-pass/deadband, wing blur, collision impulse smoothing,
shadow texel snap. Verify: recorded 30 s chase-cam clip (Arc), heading
variance metric in tests, no staircase in pose trace.
Phase 2 — brain actually steers (1–2 commits): population decoder +
calibration table + sensitivity tests (odor side → opposite turn,
looming escape, obstacle turn-away) in CI; README sensitivity table.
Verify: pytest sensitivity suite, live WS smoke.
Phase 3 — LLM live verification (Arc's laptop, 0–1 commit): checklist
in §4, streaming Explain + scenario cache if latency > 3 s typical.
Phase 4 — graphics layers 1–4 (2–3 commits over 2 days): terrain,
procedural PBR/normal textures, instanced grass/trees/rocks, fly model
detail. Verify per-layer screenshots + fps budget.
Phase 5 — graphics layers 5–10 (2 commits): sky/fog/env, shadows,
particles, post chain + quality toggle. Verify fps on RTX 3050 (Arc),
bundle delta reported.
Phase 6 — bigger brain: MaleCNS feasibility spike (30 Dec 2026,
plan only — NOT migrated). Reference: "I Simulated a Fly's Brain
in C++" (youtu.be/f9WxXJ2Bw5A) — full MaleCNS, giant-fiber escape,
Shiu et al. LIF, "what I made up" honesty section. Our decision:
adopt MaleCNS as Phase 6 source, keep FlyWire live until extract
passes sensitivity suite; do not claim migration before that.

Data access (verified 30 Dec 2026): MaleCNS v1.0, released
2026-06-08, CC BY 4.0 (vs FlyWire CC BY-NC — commercial use no
longer blocked; attribution still required). Public GCS bucket,
no auth: storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/
flat-connectome/ — annotations feather ~14 MB (211,577 rows,
bodyId/type/superclass/somaSide), neurotransmitters ~43 MB
(body, consensus_nt), weights 1.05 GB (25.6M edges, 166,700
neurons) or traced-only ~500 MB. Optic columns xlsx ~0.1 MB
(flyconnectome/2025malecns). neuPrint male-cns:v1.0 needs free
account/token — bulk feather preferred, extract offline once,
ship only sub-CSR + provenance.json (md5s), never raw feathers
in repo (5 MB push ceiling; data-flywire today 1.5 MB total).

Extract strategy (target 5k–20k, hostable): seed types DNp01
(giant fiber, L/R), DNa steering pools, LPLC2 + LC4 looming
visual projection neurons, Foma, sugar/bitter gustatory entry,
plus all 1-hop partners of seeds, then 2-hop descending/motor
until budget. Edge budget: current 1,447n/23,324e at 18 Hz
Python; scale linearly — 10k n / ~250k e CSR float32 ≈ 2 MB
weights + indices, sparse matvec ~0.25M MAC/tick trivial vs
55 ms tick; 20k/600k still fine on Render free (512 MB) if
activity vectors float32 and no pandas at runtime. Risks
(orchestrator backend-lead review): optic-column duplication —
keep full LPLC2/LC4 type pools with type tags, do not fake one
column; DNp01 hub boundary asymmetry — pull all partners;
transmitter sign from consensus_nt, label predicted-not-measured;
male vs female dimorphism — label dataset sex in HUD/README.
Gate: sensitivity suite (odor/vision/looming) must match or
beat FlyWire table before default switch; FlyWire stays labelled
fallback during transition.

Giant-fiber escape experiment (existing looming stimulus):
named experiment panel — looming disc approach speeds swept,
measure stimulus→escape-command latency in ticks/ms, short-mode
(GF intact) vs ablation toggle "cut giant fiber" (DNp01 output
zeroed in connectome; interface term unchanged and labelled —
ablation must show connectome contribution delta, not interface).
Report escape probability + latency distribution over N trials,
export CSV. Honesty: modelled activity, interface term labelled
not-biology; latency is sim ticks, not biological ms, until
tick duration is calibrated and stated.

Validation panel (published values, cited in UI):
- von Reyn et al., Nat Neurosci 2014 (doi:10.1038/nn.3741):
  short-mode GF escape ~8 ms faster; GF jumps delay 25–30 ms,
  non-GF ~45 ms; single GF spike triggers takeoff.
- Fotowat et al., J Neurophysiol 2009 (doi:10.1152/jn.00073.2009):
  looming-evoked jump timing vs angular size.
- Ache et al., Curr Biol 2019: LPLC2/LC4 size/velocity encoding
  into GF pathway; flying landing response ~150 ms delay.
Panel shows sim value beside published value with source link,
labelled modelled-vs-measured; no cherry-picked single number.

Phase 6 sequence: (1) download traced-only feather + annotations
+ transmitters on Arc laptop/VM scratch (not repo), (2) extract
script tools/extract_malecns.py + provenance, (3) sensitivity
parity run, (4) GF experiment + ablation, (5) validation panel,
(6) default switch only after parity. 3–5 commits over days,
1–3/day ceiling respected.

Risks/unknowns: Vercel live URL still unverified (backend is local-only
by design — decide: local demo vs hosted backend; do not claim live);
scipy presence on laptop; Ollama latency on qwen2.5-coder:3b under
LiteLLM load; GLB authoring needs Arc/Blender time — procedural path
is the default; CC BY-NC blocks commercial use of FlyWire data.

Needs Arc's hands: start Ollama + backend for Phase 3, visual verdicts
+ screenshots (VM WebGL unreliable), fps check on his RTX 3050,
feather download if Phase 6 approved.


Phase 6 execution (30 Dec 2026): MaleCNS traced-only + annotations +
transmitters + optic-columns downloaded outside repo, MD5s verified
against GCS. Extract shipped data-malecns/ 7,998n/327,173e (>=5 syn,
3.1 MB), selectable --brain/FLYBRAIN_BRAIN, FlyWire default.
PARITY FAILED, default NOT switched: rate cruise escape 0.791
(FlyWire 0.000; DNp01 pool mean 0.158 tonic), odor/vision turn signs
correct, looming escape 1.000; spiking cruise escape 0.831 and
60-116 ms/tick (budget 55.6). Inhibitory-gain sweep 0.6-2.0 does
not fix cruise escape without killing thrust -- needs per-brain
escape baseline/gain calibration (measured, labelled) + spiking
optimisation (vectorise/prune) before re-running gate. Foma absent
in MaleCNS annotations, reported not invented.

Phase 6 calibration + parity pass (30 Dec 2026): per-brain escape
baseline measured on MaleCNS cruise distribution (persistent ticks
20-119/120, vision_center 0.255, inhibitory_gain 0.6): DNp01 pool
population mean rate 0.158280 (sd 0.000013), spiking 0.149167
(sd 0.042971). Decoder subtracts per-mode baseline, gain 1.1
(looming pop 0.521/0.557 -> connectome escape +0.399/+0.448 plus
labelled +0.55 interface term; vision-only +0.086/+0.127). Labelled
interface calibration not biology in payload/health/README;
re-derive via tools/measure_escape_baseline.py. Spiking vectorised
numpy/scipy CSR matvec (same LIF rule, stdlib fallback, engine in
params): tick medians VM rate ~3.5 ms, spiking ~17 ms vs 55.6 ms
budget (was 60-116 ms). Parity re-run both brains/modes: MaleCNS
rate cruise escape 0.000 looming 0.949 odor -0.522/+0.480 vision
+0.381/-0.410; spiking cruise 0.015 looming 0.982 signs preserved.
Gate passed -> default switched to MaleCNS (CC BY), FlyWire
selectable --brain flywire rollback. Interface term still carries
most steering sign/magnitude; connectome does not steer alone.
