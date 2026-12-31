# Guide: run, bridge, layout, frontend, hosting

Moved verbatim from the old long README on 2026-12-31 (docs/CI
track). Dated claims inside (test counts, tick timings) are as
written then; the README and [measurements.md](measurements.md)
carry the current summary. If this guide and the code disagree,
the code and `/health` win.

## Run
```bash
ollama pull qwen2.5-coder:3b   # once; ollama serve running
python -m flybrain.cli "a looming shadow approaches and vinegar smell drifts in"
python -m flybrain.cli --no-llm "sweet sugar taste"   # labelled fallback
python -m flybrain.cli --json "hot dry wind gust"
python -m flybrain.cli --no-llm --mode spiking "looming shadow"  # LIF option
python -m flybrain.cli --validate        # load/validation report for the data
python -m flybrain.cli --benchmark       # internal consistency checks
python -m flybrain.cli --no-llm "looming shadow" --viz-json viz.json --viz-html viz.html
python -m flybrain.cli --no-llm --preset looming_shadow --cache-dir .cache
python -m flybrain.cli --no-llm --preset looming_shadow --ablation 5 --seed 0
python -m flybrain.cli --compare-models qwen2.5-coder:3b,llama3.2:3b
python -m flybrain.cli --no-llm --preset food --run-log runs.jsonl --trace-csv trace.csv
python -m unittest discover -s tests -v
```
Stdlib only for the core — no pip installs needed.

## Live bridge (frontend <-> connectome)
```bash
pip install -r requirements-server.txt
python3 -m flybrain.server            # FastAPI on http://localhost:8000
python3 -m flybrain.server --no-llm   # connectome-only, LLM reported offline
cd frontend && npm install && npm run dev   # VITE_API_URL defaults to :8000
```
- `GET /health` — connectome stats, sign counts, channel coverage, Ollama
  availability, `llm_status: connected | connectome-only`, plus
  (Phase 0) `server_time` (wall + monotonic), measured `tick_ms`
  {last, avg, max over a rolling 180-tick window, budget 55.6 ms,
  over-budget count}, `load_warnings` (unreachable motor neurons,
  missing modalities, loader warnings — surfaced, not hidden),
  `decoder_filter` constants and `persistent_state` configuration.
- `WS /ws` — bidirectional: server streams ticks at ~18 Hz (fly pose,
  sensory, decoder motor, raw motor readout, real top-pathway edges).
  Each payload carries a per-session monotonic `seq` (never resets,
  even on world reset), `server_time` {wall_unix, monotonic_s} for
  client interpolation, measured `tick_ms` compute, filtered
  `commands` plus unfiltered `commands_raw`, and `brain_state`
  (persistent state carried or not, steps/tick). Browser sends
  `place_food / place_obstacle / spawn_threat / set_light /
  run_scenario / explain / set_mode / pause / reset` mutations.
- Persistent connectome state (Phase 1): rate mode carries the
  activation vector across ticks at 4 steps/tick (was 12 steps from
  a=0 every tick); spiking mode carries membrane + refractory +
  previous-spike state at 20 steps/tick (was 60 from reset). State
  resets on `reset` and on mode change. Decoded commands pass an
  interface low-pass (EMA, tau turn 0.14 s / thrust+climb 0.12 s /
  escape 0.045 s) with deadband applied AFTER smoothing (turn 0.004,
  thrust/climb 0.005, escape 0.004) so weak directional cues
  accumulate in the filter state instead of being clipped raw. This
  is actuator filtering, not biology and not decoder calibration;
  constants ride /health + every payload and must be revalidated
  against raw motor values after any Phase 2 gain change. Collision
  push-out is spread over 3 ticks plus a capped decaying velocity
  impulse instead of a one-tick positional teleport.
- The connectome steers: bilateral channels
  (`vision_left/center/right`, `looming`, `odor_left/right`) -> graph ->
  `decoder.decode_motor` (`turn = turn_right - turn_left`,
  `thrust = flight - stop`, `escape = escape_jump`) -> command filter
  -> body. Steering quality is limited — see the measured sensitivity
  table below; visible steering is still substantially body physics.
- LLM is async/event-driven only (scenario, Explain, major transition),
  in a background task; the tick loop never waits on Ollama. Offline =
  "LLM offline — connectome running directly", no fabricated reasoning.
- Phase 3 grounding: Explain never injects sensory channels; it cites
  an exact snapshot (8 panel sensors, commands, connectome-vs-interface
  components, mode, tick, state). Scenario injection is validated and
  labelled injected-not-sensed. LLM text citing any number absent from
  the snapshot is rejected (one retry, then a labelled template built
  from the snapshot). Requests carry monotonic ids, pending shows
  elapsed seconds, completion logs once per request.
- Control modes in the UI: Connectome (Rate), Connectome (Spiking),
  Evolved MLP (policy only, no reflexes), Reflex Baseline (rules only).
  Source: Auto / Live backend / Browser fallback, with WS exponential
  backoff reconnection. Neuroevolution runs in a Web Worker.
- `--normalize post|sqrt|none` (CLI/config/server): `none` keeps raw
  synapse counts and preserves E/I balance; `sqrt` compresses counts.

## Layout
- `flybrain/connectome.py` — CSR sparse graph, streaming CSV/JSON loaders with
  validation report, leaky tanh rate propagation
- `flybrain/spiking.py` — deterministic LIF spiking option (`--mode spiking`)
- `flybrain/viz.py` — visualisation data JSON (schema v1) + self-contained HTML viewer
- `flybrain/benchmarks.py` — internal consistency benchmark scenarios (`--benchmark`)
- `flybrain/ollama_client.py` — Ollama `/api/generate`, JSON modality parsing/validation, labelled fallbacks
- `flybrain/llm_provider.py` — provider selection: local Ollama (default) or hosted Inferway free lane (key from host env only)
- `flybrain/pipeline.py` — scenario → modalities → simulation → motor → interpretation
- `flybrain/translator.py` — LLM as periphery translator only (scenario→sensory,
  readout→summary); it cannot override graph dynamics
- `flybrain/schema.py` — strict sensory JSON schema (modality/intensity/confidence,
  validated, out-of-range dropped not clamped, deterministic labelled fallback)
- `flybrain/cache.py` — content-hash-keyed CSR cache (gzip JSON; optional .npz)
- `flybrain/ablations.py` — seeded degree-preserving shuffled-graph controls,
  top contributing edges / motor chain, baseline-vs-control deltas
- `flybrain/model_compare.py` — compare Ollama models on edge cases
  (ambiguous/conflict/negation/no-stimulus): schema validity, agreement, latency
- `flybrain/config.py` + `config/presets.json` — JSON config + scenario presets
- `flybrain/runlog.py` — JSONL run artifacts with deterministic fingerprint,
  CSV step-by-step activation traces
- `flybrain/cli.py` — command-line UI
- `flybrain/decoder.py` — opponent-difference motor decoder +
  `CommandFilter` interface low-pass/deadband (constants exposed)
- `flybrain/world.py` — server-side world sensing + body integration
  (collision correction spread over ticks + impulse)
- `flybrain/server.py` — FastAPI bridge, persistent session state,
  tick instrumentation (`TickStats`, `health_payload`)
- `flybrain/fast.py` — optional scipy CSR rate simulation
- `data/` — synthetic sample (labelled); `tests/` — 82 unit tests
- `pyproject.toml` / `requirements.txt` — package metadata; stdlib only

## Sign / neurotransmitter semantics
Optional CSV columns `sign` (excitatory/inhibitory/+1/-1) and
`neurotransmitter`, and/or a per-neuron `neurotransmitter` in neurons.json.
Precedence: explicit sign > transmitter column > pre-neuron transmitter
(Dale) > signed weight. Assumed signs (stated modelling assumption):
acetylcholine excitatory; GABA, histamine and glutamate inhibitory
(Drosophila GluCl); dopamine/serotonin/octopamine/tyramine modulatory
(no fixed sign). Conflicts are counted in the load report, never hidden.
`simulate()` takes separate `excitatory_gain`/`inhibitory_gain` and a
`decay` leak term, and returns saturation diagnostics.

## Limits
Rate model is the default; the LIF spiking mode is an option with stated,
unfitted parameters (no neuromodulation, no axonal delays in either mode).
Weights are row-normalised per post-synaptic neuron by default (post-normalisation
can distort E/I balance — use `--config` normalize options via the API if that
matters); shuffled controls preserve degree but not motifs, and strongest-edge
pathway tracing ignores distributed weak pathways. LLM modality
mapping is an interpretation layer, not measured receptor activity. Benchmarks
are internal consistency checks, not biological validation, and their expected
top actions apply only to the synthetic sample. Visualisation node order is
file order — no anatomical layout is implied.

## Frontend — Fly-LLM-Brain simulator (`frontend/`)
React 19 + TypeScript + Vite + Tailwind 4, Three.js via React Three
Fiber/drei, Zustand. Strict 8:2 split (left `flex-[8]`, right `flex-[2]`
min 280px), solid lab panels, 1px borders, monospace telemetry, no
glassmorphism/blur.

**Open outdoor world** (replaces the indoor box): rolling meadow terrain
with procedural canvas PBR textures (ground/bark/rock albedo+normal+
roughness, zero downloads), gradient sky dome, fog, sun + shadows,
9k-24k instanced wind-swayed grass blades (count follows adaptive-DPR
tier) + 650 instanced blooms, background instanced tree/bush/rock ring,
reflective pond, PMREM environment lighting, ACES tonemapping,
swaying bushes/trees/flowers,
drifting pollen, fence posts, rocks, branches. Click terrain (Place
Food / Place Obstacle / Place Threat modes) to drop fruit-slice food with a
wind-drifted odor plume, natural obstacles, or a looming predator swoop
(with ground shadow). Cameras: Follow Fly (chase, default), Free Orbit,
Fly-Eye POV.

**Procedural Drosophila** (no Blender/GLB): faceted compound eyes
(hexagonal ommatidia albedo+normal, clearcoat), ocelli, antennae with
feathery arista, proboscis, bristled thorax, banded 6-segment abdomen,
halteres oscillating antiphase to the wings, veined translucent wings
(flap driven by thrust/wing_speed, blur sector at speed, folded at
rest), 6 jointed legs (tripod gait landed, streamlined tuck in
flight), bank from turn rate, escape flash from the escape motor
channel. Morphology/animation math is pure and unit-tested
(`src/sim/flyMorphology.ts`).

**Autonomous behaviour** (`src/sim/engine.ts`, pure/headless-testable):
7 analytic compound-eye rays (ray-vs-cylinder, never raycasting
InstancedMesh), bilateral antennae odor (inverse-square, plume stretched
downwind), state machine CRUISING (saccades, hover/dart) / AVOIDING (bank +
climb) / FORAGING (crosswind odor casting, slow approach, land + feed +
take off) / EVADING (looming burst, steep roll) / LANDED. Soft world bound,
no walls.

**Training (Option A, in-browser):** neuroevolutionary MLP policy
(8 sensory → 10 hidden → 4 motor). Control modes separate the hybrid
from Evolved MLP (policy only) and Reflex Baseline (rules only);
generations evaluate in a Web Worker, never in the render loop. Train
toggle with 1x/5x/20x speed, episode/generation counters, reward and
success-rate readouts, best-fitness-per-generation sparkline. Each episode
boundary evaluates a population of 12 genomes in headless rollouts of the
same step function, keeps elites, breeds crossover/mutation children.
Rewards: +1.0/s max for closing on food, +10 landing, −5 collision,
−0.1/s circling. Honest scope: synthetic world, reflex+policy hybrid — not
the Python connectome and not a biological training claim.

60fps pose/telemetry lives in a mutable ref outside React; Zustand
publishes at 10 Hz — no setState in useFrame.

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
npm test && npm run build
```
Backend contract: see "Live bridge" above — bidirectional WebSocket
(`VITE_WS_BASE_URL`, default derived from
`VITE_API_BASE_URL=http://localhost:8000`; legacy `VITE_WS_URL` /
`VITE_API_URL` still honoured),
mutations up, ticks + real pathways down, exponential-backoff reconnect,
manual Auto/Live/Browser-fallback source switch. No backend detected →
labelled browser fallback with LLM offline (no fabricated reasoning).


## Hosted path (Vercel frontend + Render backend + Inferway LLM)

Runs without the laptop: frontend on Vercel, connectome backend on
Render free tier, LLM translator on the Inferway free lane
(OpenAI-compatible `https://api.inferway.ai/v1`). Round-2
critique: the previously configured model was an "uncensored"
variant — unnecessary for scenario translation/explanation in a
public science demo. `render.yaml` no longer names it; no verified
non-uncensored free-tier model id is known to this repo, so Arc
must set `INFERWAY_MODEL` in the Render dashboard to a current
non-uncensored free-tier id from the Inferway console (keep the
key set to "Free tier only"; other catalogue models may be
pay-as-you-go). Until that dashboard value is changed, the hosted
service keeps its existing env value, and
`flybrain/llm_provider.py`'s built-in default still names the old
model if the env var is unset. The connectome, strict
sensory schema and labelled fallbacks are identical to local mode;
only the translator endpoint changes. `/health` reports
`llm_provider` + `llm_status` honestly — no key or a dead key means
`connectome-only`, never a fake "connected". UI pills read
LLM LOCAL OLLAMA / LLM INFERWAY FREE LANE / LLM OFFLINE.

Exact deploy steps:

1. Render: New → Blueprint (or Web Service) from this repo —
   `render.yaml` declares the free Python service
   `fly-llm-brain-api`, health check `/health`, start
   `python3 -m flybrain.server --host 0.0.0.0 --port $PORT`.
2. Render service → Environment: paste `INFERWAY_API_KEY` yourself
   (dashboard only — never repo/frontend/chat). Optionally set
   `FRONTEND_ORIGIN` to the exact Vercel origin to restrict CORS
   (unset = `*`, acceptable for this read-only public demo: no
   auth, no secrets, mutations only move a simulated fly).
3. Wait for deploy, then open `https://<service>.onrender.com/health`
   — expect `llm_provider: "inferway"` and, with a valid key,
   `llm_status: "connected"`. Free tier sleeps when idle; first
   request can take ~1 minute to wake.
4. Vercel project → Settings → Environment Variables:
   `VITE_API_BASE_URL=https://<service>.onrender.com` and
   `VITE_WS_BASE_URL=wss://<service>.onrender.com`, then redeploy.
5. Open the Vercel URL: pill should read LIVE CONNECTOME +
   LLM INFERWAY FREE LANE; run a scenario and check provenance
   reads `inferway:<model>`. Until step 5 succeeds, hosted LLM is
   unverified — a green build alone proves nothing.

Local mode is unchanged: no env vars = Ollama
`qwen2.5-coder:3b` on `localhost:11434`. `LLM_PROVIDER=inferway`
with `INFERWAY_API_KEY` in your shell env also works locally for
testing; `LLM_PROVIDER=none` forces connectome-only.

## Round 2 (2026-12-31): true GF silencing, conflict/chase, replay

- **Giant-fiber cut is graph-level silencing.** `set_gf_cut` clamps
  the DNp01 neurons' activation to 0 on every sim step (merged with
  the user's own `silenced_ids`; restoring GF never un-silences user
  picks). Recurrent/downstream effects are therefore removed — this
  replaced the old readout-pool zeroing in the live session and in
  the escape mission (`desired_gf_cut`). Payloads carry
  `gf_silenced_ids`, `user_silenced_ids` and
  `effective_silenced_ids`. Note: the offline giant-fiber sweep in
  `flybrain/experiment.py` is a separate code path (backend track);
  check its label before quoting sweep numbers against live cuts.
- **Conflict mission** (`start_mission: conflict`): sugar and a
  looming predator appear simultaneously; metrics log the measured
  `choice`/`chosen` (`escape` vs `feed`), `choice_at_s`, peak escape
  command, peak feeding, looming/odor and displacement. Escape =
  success, feeding despite the predator = measured failure, timeout
  = neither. Nothing scripts the decision.
- **Chase mission** (`start_mission: chase`): a moving dot drives
  vision channels only (no odor/looming). The client may move it
  live with WS `set_moving_dot {pos, vel}` (`clear_moving_dot`
  removes it); catch = within 0.6 m. Frontend rendering of the dot
  is the frontend track's job; the server payload carries
  `world.moving_dot`.
- **Share/replay:** sim dt is fixed at 1/18 s regardless of wall
  clock or caller dt. WS `set_seed`, `export_session`
  (`format: json|csv`) and `import_session {bundle}`, plus
  `GET /session/export?format=json|csv`, carry seed / scenario /
  brain / mode / `data_hash` (SHA-256 of extract files) / `git_sha`
  (env `GIT_SHA`/`RENDER_GIT_COMMIT`, else local git, else honestly
  `unknown-not-a-git-checkout`). CSV exports carry the same fields
  as `# key=value` header lines and per-row columns. Import warns on
  brain/data/git mismatch instead of hiding it; brain state restarts
  from rest on import (warm-up applies), stated in the bundle.
