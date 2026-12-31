# Fly Brain LLM (rebuild)

Local LLM (Ollama, `qwen2.5-coder:3b`) + Drosophila connectome graph simulation.
The LLM maps an environmental scenario to sensory modality activations; those are
injected into sensory neurons and propagated in discrete leaky steps through a
sparse (CSR) synaptic adjacency matrix to motor output nodes; the LLM then
interprets the motor readout. No training — pre-defined synaptic weights only.

> **Brain data:** the default connectome is a **real MaleCNS v1.0
> male-CNS subcircuit** in `data-malecns/` — 7,998 neurons / 327,173
> edges (>=5 synapses, CC BY 4.0, Berg et al. Cell 2026; Janelia
> FlyEM / Google Research / Cambridge / MRC LMB), extracted by
> `tools/extract_malecns.py` (LPLC2 looming, LC4 vision L/R, ORN odor
> L/R, DNp01 giant-fiber escape, DNa turn, flight DN pool, bridge
> interneurons). It became default 2026-12-30 after sensitivity
> parity passed with a measured per-brain cruise escape baseline
> calibration (DNp01 pool is tonically driven in cruise on this
> extract; baseline subtraction is labelled interface calibration,
> not biology — see `decoder.MALECNS_ESCAPE_CALIBRATION`) and
> vectorised spiking. Measured parity (persistent ticks,
> inhibitory_gain 0.6): rate cruise escape 0.000 / looming 0.949,
> spiking cruise 0.015 / looming 0.982, odor/vision turn signs
> preserved both modes, tick medians ~3.5 ms rate / ~17 ms spiking
> on the dev VM (55.6 ms budget). **FlyWire FAFB v783 subcircuit**
> (1,447 neurons / 23,324 edges, CC BY-NC 4.0) remains selectable
> with `--brain flywire` / `FLYBRAIN_BRAIN=flywire`. See
> `DATA_LICENSE.md` and each `data-*/provenance.json`.
> Neurotransmitters are predictions; sensory/motor action labels
> are a documented simulator-interface heuristic; dynamics are a
> rate/LIF abstraction, not biological measurements; most steering
> sign/magnitude is a labelled hand-set interface term (below) --
> never claim the connectome steers alone. The old synthetic sample
> (108 neurons, `data/`) remains a labelled fallback.
> If Ollama is unreachable, a keyword/template fallback runs and is labelled
> `keyword_fallback_not_llm` / `template_fallback_not_llm` in every output.

## Giant-fiber experiment, validation, honesty (video features, 2026-12-30)

Inspired by "I Simulated a Fly's Brain in C++" (youtu.be/f9WxXJ2Bw5A),
implemented honestly at this sim's scale:

- **Giant-fiber escape experiment** (panel + `flybrain/experiment.py`):
  looming ramp speed sweep (2/4/8/16/32 ticks), paired intact vs
  "cut giant fiber" trials (DNp01 readout zeroed; labelled interface
  looming term unchanged, so the delta is connectome contribution
  only), latency distribution (median/mean/sd/min/max, escape
  probability), per-trial CSV export. Measured on MaleCNS
  (6 trials/cell, re-measured 2026-12-31 after escape-gain
  rebalance): median latency intact→cut 1→5, 2→6, 2.5→10, 4→17,
  6→no escape within window ticks by ramp; interface delta exactly
  0.000; connectome peak escape delta ≈ -0.777. Latency is 18 Hz sim ticks
  (sim ms = ticks × 55.6), **not** biological ms. A live
  "Cut giant fiber" toggle zeroes DNp01 in the running sim.
- **Validation panel**: sim values beside published measured values
  with DOI links — von Reyn et al. Nat Neurosci 2014
  (doi:10.1038/nn.3741, GF 25-30 ms vs non-GF ~45 ms), Fotowat et al.
  J Neurophysiol 2009 (doi:10.1152/jn.00073.2009, looming timing vs
  angular size), Ache et al. Curr Biol 2019
  (doi:10.1016/j.cub.2019.01.079, LPLC2 size / LC4 speed, landing
  ~150 ms). Modelled-vs-measured labelled per row; no cherry-picking.
- **"What I made up" panel**: real wiring vs hand-set interface
  terms, decoder calibration, predicted transmitters, modelled
  activity/taste/proboscis, world/body physics. The connectome does
  not steer alone.
- Sugar/bitter: taste intensity drives the real 211-neuron MaleCNS
  gustatory pool (2026-12-31; pool mean cruise 0.237 -> taste=1
  0.973). MaleCNS annotations carry no sweet/bitter valence for
  these types and there is no proboscis motor pool, so valence,
  FEEDING state and proboscis extension remain modelled interface
  terms, labelled as such.

## Improvements pass (2026-12-31): connectome share, taste, learning

Measured before/after (rate, steady state, MaleCNS unless stated):

- **Vision turn connectome share 0.3%/7.3% -> 32%/28%** (left/right):
  evoked composite readout -- DNa + DNb walk + DNp01 side
  differences with measured cruise baselines subtracted
  (`decoder.MALECNS_TURN_CALIBRATION`). Readout selection + interface
  gains, not biology. Reducing the vision/odor interface
  coefficients instead broke forage/choice missions (measured), so
  coefficients are unchanged.
- **Looming escape connectome share 42% -> 50%** (MaleCNS gain
  1.1 -> 1.5; connectome 0.399 -> 0.545 vs unchanged +0.55
  interface) and **30% -> 38%** on FlyWire (escape gain 5 -> 7).
  Cruise escape stays 0.000; vision-only connectome escape 0.117
  stays below escape thresholds.
- **Odor turn share stays ~5% and sign stays interface**: the graph
  does not lateralise odor correctly in any measured pool
  (odor-right connectome component remains left-signed). Disclosed
  in the trace, not hidden.
- **Taste pool wired** (above): gustatory neurons were already in
  the extract as undriven interneuron seeds; now labelled
  sensory/gustatory and driven by taste intensity
  max(sweet, bitter). Near-food thrust rises through the graph
  (0.211 -> 0.261 at taste=1); modelled body slow-down near sugar
  keeps landing physically possible.
- **Odor->food learning** (`flybrain/learning.py`, panel plot):
  Rescorla-Wagner associative weight (alpha 0.25), odor A rewarded /
  B unrewarded / extinction protocol, bounded labelled interface
  bias (max 0.18) on odor approach. Modelled plasticity -- no
  mushroom-body circuit is labelled in the extract and sim dynamics
  have no plasticity. Not biology, not connectome output.


## Causality trace + viewer trials (core demo, 2026-12-30)

Mission Mode still read as scripted theatre, so the demo layer was
rebuilt around falsifiable causality (`flybrain/causality.py`,
CausalityHud top-left):

- **Live trace, every tick**: sensor channels -> named pool
  population means with neuron counts (ORN L/R, LPLC2, LC4 L/R,
  DNp01, DNa L/R, flight DN, gustatory) -> decoder connectome vs
  interface split with shares -> filtered motor command. All
  payload values from the same tick; taste pool carries intensity
  only, valence is interface (above). Where the interface share is high, it -- not
  the graph -- dominates that command, and the UI says so.
- **Viewer trials**: place food/bitter/threat/obstacle anywhere
  (threat position honoured exactly, no pull-in clamp) or hit
  Randomised trial (server picks kind/place from a logged seed).
  Outcome is measured from world ground truth: response latency
  in ticks, min/final distance, peaks (odor/looming/prox/escape
  connectome vs interface, turn connectome vs interface), GF
  intact/cut. Timeout, no response, contact and landing near
  bitter are recorded failures with numbers. No score.
- **Guided tour (demoted missions)**: the four missions +
  full-tour sequence remain as a collapsed, labelled
  scripted-stimulus tour; steering is live, outcomes measured,
  no score/banner. Forage 11.9 s, escape intact 1 vs cut 5 ticks,
  choice sugar 9.4 s, obstacle 5.8 s headless (MaleCNS).

Mutations: `start_trial` {kind, pos}, `random_trial` {seed?},
`stop_trial`; tour: `start_mission`/`stop_mission`. `causality`
and `trial` ride every tick payload; /health lists definitions.
Browser fallback has no pools/trial engine and the HUD says so.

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

## FlyWire data (bundled extract + re-extraction)
`data-flywire/` was the default until 2026-12-30 (MaleCNS parity
pass, above); it remains selectable with `--brain flywire`. Sign counts
from predicted transmitters: 15,256 excitatory / 7,641 inhibitory /
427 modulatory edges. 9 motor neurons are unreachable from the kept
sensory seeds inside the subcircuit and mechanosensory / gustatory /
thermosensory / hygrosensory modalities have no sensory neurons
(both reported in /health `load_warnings`, not hidden).

### Measured sensitivity (Phase 2: before / after Fix 1 2026-12-28; spiking + calibration table 2026-12-29)

**Before** (max-per-action readout, inhibitory_gain 1.0, persistent
30 ticks x 4 steps, gain 1.6, cruise tonic `vision_center=0.255`;
pinned by `tests/test_phase01.py`): cruise turn +0.023 / thrust
0.230 / escape 0.000 (escape pool mean -0.034); odor-left turn
**+0.025**, odor-right turn **+0.035** (side-blind, both rightward);
vision-left turn +0.012, vision-right +0.067 (never turns left);
looming (world channels: vision 0.8/0.8 + mechanosensory 0.5)
escape pool mean **-0.072** -- looming *inhibited* escape; pure
looming escape readout +0.026. Spiking DNp01 never spiked at
defaults (membrane ~-0.5/-1.4 under looming). Placed obstacles were
not sensed at all (branch height 0.3 vs vision rays at cruise
altitude ~1.6 m: PROX 0).

**After** (population-mean readout, inhibitory_gain 0.6 in both
modes, per-action interface gains, bilateral interface term,
CommandFilter at 18 Hz, same protocol; pinned by
`tests/test_causality.py`). Turn/escape split into connectome vs
interface components exactly as every tick payload reports them
(`command_components`):

| condition | turn (connectome + interface) | thrust | escape (connectome + interface) |
|---|---|---|---|
| cruise tonic | **-0.006** (-0.006 + 0.000) | 0.162 | 0.000 (-0.023 + 0.000) |
| odor left strong | **-0.427** (+0.073 - 0.500) | 0.362 | 0.000 |
| odor right strong | **+0.533** (+0.033 + 0.500) | 0.434 | 0.000 |
| vision left strong | **+0.411** (+0.031 + 0.380) | 0.278 | 0.000 |
| vision right strong | **-0.432** (-0.052 - 0.380) | 0.257 | 0.000 |
| looming world channels | -0.201 (-0.201 + 0.000) | 0.800 | **0.884** (+0.334 + 0.550) |
| looming pure (+tonic) | -0.193 (-0.193 + 0.000) | 0.617 | **0.888** (+0.338 + 0.550) |

**Spiking mode, same protocol** (30 ticks x 20 LIF steps,
inhibitory_gain 0.6, filtered; measured 2026-12-29, pinned by
`tests/test_sensitivity.py`): cruise turn 0.000 / thrust 0.148 /
escape 0.000; odor left turn **-0.451**, odor right **+0.500**;
vision left **+0.380**, vision right **-0.429**; looming escape
**0.644** with connectome turn component +0.333. Honesty: the
2+2 DNa turn pools do not spike under odor/vision at calibrated
gain, so spiking odor/vision turn is ~100% labelled interface
term; the connectome's spiking contribution is thrust, looming
turn/escape share and DNp01 spiking.

**Calibration table** (all interface, none biology; source of
truth `flybrain/decoder.py:calibration_info()`, also in /health
`decoder_calibration`): population gains turn x4 / thrust x14 /
escape x7 / walk x6 / proboscis x6; E/I inhibitory_gain 0.6 both
modes (1.0: looming inhibits escape; 0.4: cruise false
positives); bilateral coefficients odor_turn 0.5 (diff scale
0.02, gate floor 0.15 span 0.25), vision_turn 0.38 (scale 0.25),
vision_center_turn 0.9 (floor 0.45), looming_escape 0.55.
Per-stimulus connectome-vs-interface split is the table above
(rate) and `command_components` in every payload.

**Mode switching (Phase 2, playtest Fix 2):** rate<->spiking
switches preserve both modes' carried state and the command
filter; a cold entry (session start, after reset, first spiking
entry) pre-rolls warm-up steps on the current injection (rate
32, spiking 120, reported as `brain_state.warmup_steps`) so
motors do not flatline or ramp for seconds. Only `reset` clears
brain state. Reflex/MLP remain browser-owned.

Looming escape clears 0.3 filtered on tick 1 after onset in rate
mode (0.488, 0.690, 0.761, 0.781) and spiking mode (0.390, 0.503,
0.832, 0.927) -- inside the 4-tick / ~200 ms budget both ways.
Spiking at inhibitory_gain 0.6: DNp01-left spikes intermittently
under looming (5 spikes / 10 ticks) and never in cruise/odor/
vision; at 1.0 it never spikes. World-level (live `Session`,
objects cleared first): food placed 3.5 m away at +/-0.6 rad bearing
reduces heading error from 0.600 rad to min 0.337 (left) / 0.004
(right) within 3 s -- the left/right asymmetry is real (wind plume
plus the connectome's right-biased turn component); a branch placed
2 m ahead registers prox 0.75, state AVOIDING, heading turns away
+0.173 rad over 2 s; `spawn_threat` (now 1.7 m ahead, looming 0.59)
clears escape 0.3 by tick 2 with state EVADING.

**Honest labelling -- read this before quoting any number above.**
The sign flips for odor/vision turn and most of the escape
magnitude are **not connectome output**. They come from a hand-set
bilateral-difference interface term (odor approach: turn toward the
stronger antenna; vision avoid: turn away from the stronger side;
looming escape floor 0.55 x looming channel), labelled
`interface_not_connectome_not_biology` in code, /health
(`decoder_calibration`) and every payload. It exists because
measurement showed no single linear readout of this extract gives
both behaviours: odor side lateralises the flight pool one way
(left/right population means swap), vision lateralises it the
opposite way, and the DNa turn pools stay right-biased for odor on
either side (+0.073/+0.033 connectome turn above -- still
side-blind). What the connectome itself now contributes, after
population-mean readout and E/I rebalancing (inhibitory_gain 0.6:
cruise bias ~0, looming escape mean +0.048/max +0.090 vs -0.072 at
1.0, no saturation change; 0.4 was rejected for cruise/vision
escape false positives), is thrust, the looming turn, ~0.33 of
escape, and DNp01 spiking under looming. Population gains
(turn x4, thrust x14, escape x7), the E/I rebalance and the
bilateral coefficients are interface calibration of an abstract
rate/LIF model -- not biology, not fitted parameters, and never to
be described as the connectome steering on its own. The
max-per-action readout remains in every payload as `motor_raw`
audit; `motor_population_by_side` shows the flight-pool
lateralisation directly.

Re-extract or change the subcircuit size:
```bash
# 1. proofread_connections_783.feather (852 MB) from
#    https://zenodo.org/records/10676866
# 2. Supplemental_file1_neuron_annotations.tsv from
#    github.com/flyconnectome/flywire_annotations
pip install pandas pyarrow
python3 tools/extract_flywire.py \
    --connections proofread_connections_783.feather \
    --annotations Supplemental_file1_neuron_annotations.tsv \
    --out data-flywire/ --max-neurons 1500 --min-synapses 5
```
The extractor is deterministic, refuses to invent unmatched seeds,
prunes isolated neurons, and writes `provenance.json` with input
checksums and selection counts. Server ticks use the scipy CSR path
(`requirements-server.txt`) when present. Measured tick compute
(VM, 2026-12-28; re-measure on the target laptop via /health
`tick_ms`): rate-mode session tick mean 5.2 ms with scipy (pathways
payload dominates; pure-Python simulate alone is 13.4 ms median at
4 steps/tick vs 38.8 ms at the old stateless 12); spiking session
tick mean 12.4 ms at 20 persistent steps (was ~120 ms mean at 60
stateless steps — over the 55.6 ms budget). Command-filter noise,
same runs: white-noise input variance ratio filtered/raw ~0.20;
live rate run mean |delta turn| 0.00060 raw -> 0.00046 filtered
(variance is dominated by real signal change, so the live reduction
is modest); spiking thrust mean |delta| 0.0288 -> 0.0093.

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
(OpenAI-compatible `https://api.inferway.ai/v1`, default model
`qwen/qwen4-35b-a3b-uncensored` — a free-tier Qwen model; other
catalogue models are pay-as-you-go, so keep the key set to
"Free tier only" in the Inferway console). The connectome, strict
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
