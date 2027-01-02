# Measurements & honesty log

Moved verbatim from the old long README on 2026-12-31 (docs/CI
track) so the README can stay short. Nothing here was re-measured
during the move: dates in headings are when each number was
measured, and several numbers were superseded by later passes
(e.g. the 2026-12-28/29 sensitivity table predates the 2026-12-31
escape-gain rebalance in the improvements section). Read the
newest section for a given claim, and treat every number as
"measured on the dev VM / shipped extract at that date", not as a
biological constant. The short summary table lives in the
[README](../README.md); calibration source of truth is
`flybrain/decoder.py:calibration_info()` and `/health`.

> **Round-2 superseded notices (2026-12-31):** (1) Any
> real-vs-shuffled numbers in this log are **SUPERSEDED** pending
> the backend track's null-model rerun (`docs/null-models.md`) —
> do not quote them. (2) Giant-fiber "cut" numbers measured with
> DNp01 *readout zeroing* predate true in-graph silencing in the
> live session/escape mission; the offline sweep path is being
> reconciled by the backend track. Live-cut behaviour now: DNp01
> activation clamped to 0 every step, recurrent effects removed.

## Origin note (former README intro)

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


## 2027-01-02 phase: odor audit, social fly, optic audit, perf

- **Odor lateralisation (pre-registered)**: ALPN selected on
  train seeds 0-49 (50/50 paired sign-correct), held-out seeds
  1000-1099 **100/100**, Dale-preserving null N=100 p=0.0099,
  z=+24.9. ALLN also 100/100; LH/MBON/composite 0/100; DNa01
  100/100 at +0.0003 magnitude. **Bilateral-gradient validity
  check failed** (ALPN score left-signed at every bilateral
  gradient, e.g. 0.4/0.8 -> -0.040), so ALPN adopted as
  causality-trace pool only; decoder unchanged, odor sign
  remains interface-carried. Full protocol/results:
  docs/odor-lateralisation-audit.md, docs/odor-audit-results.json.
- **Second fly**: same MaleCNS worker graph, second RateSim
  state, half tick rate, modelled conspecific sensing labelled
  `modelled_conspecific_sensing_not_social_circuit`, guard sheds
  companion after sustained worker tick >28 ms.
- **Optic audit**: extract has ol_intrinsic 950 / Tm 380 / LC 893
  but R1-R8/L1-L5/Mi = 0 and no column coordinates; vision is
  LC4/LPLC2 pool injection, optic pools barely respond
  (docs/optic-audit.md). Pack v2 preserves super/cell class.
- **Perf**: main gzip 106.8 kB, lazy scene 259.2 kB, total JS
  gzip 389.5 kB, budget-checked (docs/perf-budget.md);
  DevMeter p50/p95/p99/1%-low + copyable perf sample.
- Tests: Python 243 (2 skipped), frontend 194/194, build clean.
