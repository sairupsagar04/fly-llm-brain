# LC10a → AOTU019/AOTU025 → DNa01/DNa02 path audit

Question: does the MaleCNS extract contain the LC10a pursuit
pathway, which descending neuron does it actually terminate on,
and should the turn decoder read DNa02 R−L, DNa01 R−L, or keep
the shipped composite? Audit + held-out evaluation 2026-12-31.
Reproduce: `python3 tools/lc10_path_audit.py --seeds 50`
(`--raw-dir ~/workspace/malecns-raw` for the raw-feather recheck
when pyarrow is available).

Weights below are post-normalised signed weights as loaded (each
post row sums to ~1 in |w|): `sum_weight` over a pool→pool block
is comparable across blocks into the same post pool, it is not a
synapse count. The shipped extract was built with
`min_synapses=5` (`data-malecns/provenance.json`), so every
audited edge already passed the ≥5 raw-synapse filter at extract
time. Raw recheck in this environment: pyarrow is not installed,
so the 485 MB feather was **not** re-read; the tool reports that
honestly instead of pretending (`raw_recheck.checked=false`).

## Pools in the extract

| type | total | L | R | role | transmitter (predicted) |
|---|---:|---:|---:|---|---|
| LC10a | 56 | 25 | 31 | interneuron | acetylcholine |
| AOTU019 | 2 | 1 | 1 | interneuron | gaba |
| AOTU025 | 2 | 1 | 1 | interneuron | acetylcholine |
| DNa01 | 2 | 1 | 1 | motor (turn_left/right) | acetylcholine |
| DNa02 | 2 | 1 | 1 | motor (turn_left/right) | acetylcholine |

LC10a in-degree is 711 edges, of which **1** is from a sensory
neuron (710 interneuron). The vision channels drive LC4, not
LC10a, in this extract. A chase-dot stimulus therefore has to
inject the LC10a pool directly — a labelled interface sensory
mapping, exactly as looming drives LPLC2. Everything downstream
of LC10a is graph propagation; the injection itself is interface,
not biology, and must be labelled as such wherever it ships.

## Direct blocks (edges / sum of post-normalised weights)

| block | edges | sum_w | structure |
|---|---:|---:|---|
| LC10a:left → AOTU025:left | 24 | +0.772 | ipsilateral excitatory |
| LC10a:right → AOTU025:right | 27 | +0.711 | ipsilateral excitatory |
| LC10a:left → AOTU019:left | 17 | +0.151 | ipsilateral |
| LC10a:right → AOTU019:right | 18 | +0.214 | ipsilateral |
| AOTU025:left → DNa02:left | 1 | +0.0126 | ipsilateral excitatory |
| AOTU025:right → DNa02:right | 1 | +0.0117 | ipsilateral excitatory |
| AOTU019:left → DNa02:right | 1 | −0.0172 | contralateral inhibitory |
| AOTU019:right → DNa02:left | 1 | −0.0182 | contralateral inhibitory |
| AOTU019:left → DNa01:right | 1 | −0.0035 | contralateral, weak |
| AOTU019:right → DNa01:left | 1 | −0.0024 | contralateral, weak |

No direct LC10a→DNa01 or LC10a→DNa02 edges. No AOTU025→DNa01
edges at all. The canonical push–pull structure is present and
terminates on **DNa02**: ipsilateral excitation via AOTU025 plus
contralateral inhibition via AOTU019 both push DNa02 R−L toward
the dot side; DNa01 receives only the weak contralateral
inhibitory branch (~5× smaller weights).

Two-hop LC10a→X→DNa (sum of weight products over all
intermediates X): DNa02 — 483 paths, sum +0.0543 (top
intermediates AOTU025 +0.0180, AOTU001 +0.0076, AOTU019 −0.0065,
AOTU016_a +0.0062, AOTU012 +0.0048); DNa01 — 57 paths, sum
+0.00015. The pathway is not only AOTU019/025 — several other
intermediate types contribute to DNa02 — but every route
overwhelmingly favours DNa02 over DNa01.

## Deterministic response (no noise, peak 1.0)

Protocol: cruise warm-up, sustained LC10a left/right pool
injection + cruise `vision_center=0.255`, 40 ticks × 4 steps,
mean of last 10, pure decoding.

| pool mean | left dot | right dot |
|---|---:|---:|
| LC10a:left / right | 0.963 / −0.008 | −0.008 / 0.959 |
| AOTU025:left / right | 0.850 / −0.011 | −0.015 / 0.827 |
| AOTU019:left / right | 0.312 / 0.010 | −0.008 / 0.396 |
| DNa02:left / right | 0.084 / −0.001 | 0.006 / 0.062 |
| DNa01:left / right | 0.008 / 0.003 | 0.003 / 0.009 |

Decoder turn connectome component by readout (gain 5.0 for both
single-type candidates, cruise R−L baselines subtracted —
`decoder.DNA_CANDIDATE_CALIBRATION`):

| readout | left dot | right dot | lateralisation |
|---|---:|---:|---:|
| DNa02 R−L (primary candidate) | −0.364 | +0.343 | **0.354** |
| DNa01 R−L (control candidate) | −0.046 | +0.008 | 0.027 |
| composite (shipped default) | −0.731 | +0.561 | 0.646 |

The composite lateralises even more under LC10a injection —
largely via the walk-pool side difference it includes — so chase
success is not unique to DNa02. DNa02's value is clean
attribution: a single named descending type with the audited
pathway behind it, no walk/escape-side mixing.

## Pre-registered adoption rule and held-out evaluation

Fixed before the held-out run (`experiment.LC10_ADOPTION_RULE`):
primary metric = held-out lateralisation of the decoder turn
component; secondary = sign accuracy (|turn| ≥ 0.05 toward the
dot). Adopt DNa02 R−L as an **opt-in pursuit readout** iff
lateralisation_dna02 > lateralisation_dna01 **and**
sign_accuracy_dna02 ≥ 0.90 on held-out seeds (seed_base
20270101, disjoint from the deterministic protocol that set
gain/baselines). Switching the **default** readout additionally
requires non-inferior vision-channel lateralisation vs the
composite.

Held-out result (50 paired seeds, seed_base 20270101, 100
dot trials; also bundled in `frontend/public/null-results.json`
under `lc10_chase_held_out`):

| readout | mean turn left dot | mean turn right dot | lateralisation | sign accuracy |
|---|---:|---:|---:|---:|
| DNa02 R−L | −0.363 | +0.341 | **+0.352** | **100/100** |
| DNa01 R−L | −0.047 | +0.007 | +0.027 | 20/100 |
| composite | −0.730 | +0.557 | +0.644 | 100/100 |

Adoption rule met for DNa02 as opt-in pursuit readout
(0.352 > 0.027 and sign accuracy 1.00 ≥ 0.90).

Vision-channel check (null-bench protocol, deterministic):
DNa02 R−L evoked turn is +0.008 for vision_left and −0.021 for
vision_right (lateralisation ≈ 0.014), vs composite vision
lateralisation +0.166. DNa02 is a pursuit-specific readout, not
a general steering readout; odor evoked DNa02 deltas are ~0 and
wrong-signed, like every other pool. **Decision: adopt DNa02 R−L
as opt-in pursuit readout
(`decode_calibrated(turn_readout="dna02", named_populations=...)`,
raises without named pools — no silent fallback); composite
stays the default. DNa01 candidate rejected on the primary
metric.**

## Chase-dot challenge: backend spec (for server/world/frontend tracks)

Paths exist, so a chase-dot challenge is backend-feasible without
inventing wiring. Spec for the integrating tracks (not
implemented here — server/world/frontend were out of scope):

- **Stimulus channel** `dot_left` / `dot_right` (0..1, from dot
  bearing/proximity in the world): inject the LC10a left/right
  pool at that value, cruise `vision_center` unchanged. Label in
  every payload: `dot_channel_kind =
  "interface_sensory_mapping_lc10a_pool_injection_not_biology"`.
  Do not route the dot through `vision_left/right` (LC4): that
  drives the avoid pathway and would fight the pursuit readout.
- **Readout**: pure-connectome decode with
  `turn_readout="dna02"` and named populations
  `DNa02:left/right` from the activation vector; interface
  steering terms off for the challenge score (otherwise the
  hand-set vision/odor terms, not the pathway, do the chasing).
  Report composite turn alongside for comparison, labelled.
- **Success criterion** (pre-registered, same bar as the held-out
  eval): sustained dot on one side → mean turn over the last 10
  ticks ≤ −0.05 (left) / ≥ +0.05 (right); in free flight, heading
  error to the dot decreases over the trial window. Report
  per-seed success rate with Wilson CI, failures included.
- **Controls that must ship with it**: (1) silence AOTU025
  (both ids) via `silenced_ids` — DNa02 lateralisation should
  drop by roughly the AOTU025 share; (2) silence LC10a pool —
  chase turn should collapse to cruise; (3) one
  `sign_preserving_degree` null seed
  (`run_null_one_seed`) under the same dot protocol. If the
  controls don't move the metric, the challenge is measuring
  the interface mapping, not the pathway — say so.
- **Honesty labels**: LC10a injection is interface; activity is
  modelled rate dynamics; transmitter signs are predicted;
  DNa02 gain/baseline are interface calibration. The claim
  supported is "the extract's LC10a→…→DNa02 wiring lateralises
  turn toward an injected LC10a pool in this readout", nothing
  stronger.

## Code map

- `flybrain/experiment.py` — `lc10_path_audit`,
  `run_lc10_chase_trials`, `LC10_ADOPTION_RULE`.
- `flybrain/decoder.py` — `DNA_CANDIDATE_CALIBRATION`,
  `decode_calibrated(turn_readout=..., named_populations=...)`.
- `tools/lc10_path_audit.py` — audit + held-out eval CLI, raw
  recheck when pyarrow exists.
- `tests/test_silencing_decoder.py` — pool/path/readout tests.
