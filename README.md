# Fly Brain LLM (rebuild)

Local LLM (Ollama, `qwen2.5-coder:3b`) + Drosophila connectome graph simulation.
The LLM maps an environmental scenario to sensory modality activations; those are
injected into sensory neurons and propagated in discrete leaky steps through a
sparse (CSR) synaptic adjacency matrix to motor output nodes; the LLM then
interprets the motor readout. No training — pre-defined synaptic weights only.

> **Honesty note:** the bundled `data/` is a **synthetic sample** (108 neurons,
> 753 edges, hand-designed toy circuit from `tools/generate_synthetic.py`
> with bilateral channels + E/I competition) — it is **not FlyWire data** and its
> readouts are not biological measurements. Swap in real FlyWire exports below.
> If Ollama is unreachable, a keyword/template fallback runs and is labelled
> `keyword_fallback_not_llm` / `template_fallback_not_llm` in every output.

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
  availability, `llm_status: connected | connectome-only`.
- `WS /ws` — bidirectional: server streams ticks at ~18 Hz (fly pose,
  sensory, decoder motor, raw motor readout, real top-pathway edges);
  browser sends `place_food / place_obstacle / spawn_threat / set_light /
  run_scenario / explain / set_mode / pause / reset` mutations.
- The connectome steers: bilateral channels
  (`vision_left/center/right`, `looming`, `odor_left/right`) -> graph ->
  `decoder.decode_motor` (`turn = turn_right - turn_left`,
  `thrust = flight - stop`, `escape = escape_jump`) -> body.
- LLM is async/event-driven only (scenario, Explain, major transition),
  in a background task; the tick loop never waits on Ollama. Offline =
  "LLM offline — connectome running directly", no fabricated reasoning.
- Control modes in the UI: Connectome (Rate), Connectome (Spiking),
  Evolved MLP (policy only, no reflexes), Reflex Baseline (rules only).
  Source: Auto / Live backend / Browser fallback, with WS exponential
  backoff reconnection. Neuroevolution runs in a Web Worker.
- `--normalize post|sqrt|none` (CLI/config/server): `none` keeps raw
  synapse counts and preserves E/I balance; `sqrt` compresses counts.

## Use real FlyWire data
No FlyWire data is bundled (the v783 proofread connections file alone is
852 MB). `tools/extract_flywire.py` extracts a 500-2,000 neuron
sensorimotor subcircuit from a real export you download (Zenodo record
10676866, CC BY-NC 4.0; cell types from FlyWire Codex), with argmax
neurotransmitter predictions and a flagged cell-type role heuristic.
`flybrain/fast.py` runs the same rate update via scipy CSR when scipy is
installed. Manual route:
1. Export/download a FlyWire (or hemibrain) edge list and neuron table.
2. Save edges as `connections.csv` with columns `pre,post,weight`
   (aliases `source/target`, `pre_root_id/post_root_id`,
   `synapses/count/synapse_count` also accepted; edges to neurons missing
   from the neuron file are skipped and counted, never invented).
   Run `--validate` first: the report counts rows read/kept/skipped (with
   reasons), duplicates merged, self-loops, negative/zero weights, weight
   range, role/modality/action coverage, isolated neurons and motor neurons
   unreachable from any sensory neuron. `--strict` fails on any warning.
3. Save neurons as `neurons.json`: `{"neurons":[{"id":...,"name":...,
   "role":"sensory|interneuron|motor","modality":"vision|olfaction|mechanosensory|gustatory|thermosensory|hygrosensory","action":"walk|..."}]}`
   — you must supply the sensory/motor classification from FlyWire cell-type
   annotations; this code does not guess it.
4. Run with `--connections your.csv --neurons your.json --source-label "FlyWire <version>"`.

## Layout
- `flybrain/connectome.py` — CSR sparse graph, streaming CSV/JSON loaders with
  validation report, leaky tanh rate propagation
- `flybrain/spiking.py` — deterministic LIF spiking option (`--mode spiking`)
- `flybrain/viz.py` — visualisation data JSON (schema v1) + self-contained HTML viewer
- `flybrain/benchmarks.py` — internal consistency benchmark scenarios (`--benchmark`)
- `flybrain/ollama_client.py` — Ollama `/api/generate`, JSON modality parsing/validation, labelled fallbacks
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
- `data/` — synthetic sample (labelled); `tests/` — 38 unit tests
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
with vertex-colour grass, gradient sky dome, fog, sun + shadows, 1,400
instanced grass tufts + 260 instanced blooms, swaying bushes/trees/flowers,
drifting pollen, fence posts, rocks, branches. Click terrain (Place
Food / Place Obstacle / Place Threat modes) to drop fruit-slice food with a
wind-drifted odor plume, natural obstacles, or a looming predator swoop
(with ground shadow). Cameras: Follow Fly (chase, default), Free Orbit,
Fly-Eye POV.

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
(`VITE_WS_URL`, default derived from `VITE_API_URL=http://localhost:8000`),
mutations up, ticks + real pathways down, exponential-backoff reconnect,
manual Auto/Live/Browser-fallback source switch. No backend detected →
labelled browser fallback with LLM offline (no fabricated reasoning).
