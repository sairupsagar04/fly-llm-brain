# Fly Brain LLM (rebuild)

Local LLM (Ollama, `qwen2.5-coder:3b`) + Drosophila connectome graph simulation.
The LLM maps an environmental scenario to sensory modality activations; those are
injected into sensory neurons and propagated in discrete leaky steps through a
sparse (CSR) synaptic adjacency matrix to motor output nodes; the LLM then
interprets the motor readout. No training — pre-defined synaptic weights only.

> **Honesty note:** the bundled `data/` is a **synthetic sample** (108 neurons,
> edges, generated for this rebuild) — it is **not FlyWire data** and its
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
Stdlib only — no pip installs needed.

## Use real FlyWire data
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
React + TypeScript + Vite + Tailwind, Three.js via React Three Fiber/drei,
Zustand. Strict 8:2 split: 3D lab arena (procedural articulated Drosophila,
obstacles, looming threat, food plume, light toggle, Free Orbit / Follow Fly /
Fly-Eye POV, floating toolbar) + 20% brain/LLM telemetry board (min 280px:
status/tick/state, 3-layer connectome SVG with excitatory/inhibitory edges,
motor bars, LLM reasoning feed, event log). 60fps pose/telemetry lives in a
mutable ref outside React; Zustand publishes at 10 Hz — no setState in useFrame.

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
npm test && npm run build
```
Backend contract: WebSocket `VITE_WS_URL` (default derived from
`VITE_API_URL=http://localhost:8000` → `ws://localhost:8000/ws`) emitting the
per-tick JSON payload (tick/fly/sensory/motor/state/llm). No backend detected
→ labelled **Mock Mode** with a built-in mock connectome loop (obstacle
avoidance, looming escape, odor approach, simulated LLM logs — explicitly
labelled mock, no Ollama call).
