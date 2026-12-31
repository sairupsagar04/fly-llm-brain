# Null models: is the steering in the wiring, or in the structure?

Internal control on the MaleCNS v1.0 subcircuit extract
(7,998 neurons / 327,173 edges) with abstract rate dynamics and
labelled readout calibration. Beating a null shows the destroyed
structure matters for that component **in this system**; it is not
biological validation. Failing to beat a null means that component
must not be described as connectome steering. Negative results are
reported verbatim below and in `frontend/public/null-results.json`.

## What was wrong before (critique round 2, 2026-12-31)

The previous shuffle permuted presynaptic endpoints alone and left
sign/transmitter with the postsynaptic slot. In the real extract
Dale consistency is exact (0 mixed-sign presynaptic neurons), but
in the control an excitatory neuron could emit inhibitory edges:
the null destroyed Dale consistency as well as specific wiring, so
"real beats shuffled" could partly mean "real is Dale-consistent".
Results from that version are not comparable and are superseded.

## The three nulls

All seeded, all exact invariants verified per run
(`shuffle_bench.shuffle_invariants`, first seed in the JSON;
invariants hold by construction for every seed).

### `sign_preserving_degree`

Whole `(pre, sign, transmitter)` tuples permuted among post slots
**of the same sign**. Signed weight stays with the post slot.

- Preserved exactly: neuron/edge counts, in-degree, out-degree,
  per-post excitatory/inhibitory in-degree, per-post signed-weight
  profile, sign counts, transmitter counts, `(pre, sign,
  transmitter)` tuple multiset, Dale consistency (each neuron
  emits one sign/transmitter, exactly as in the real graph).
- Destroyed: which neurons connect to which.
- No self-loops, no duplicate pairs (swap repair within sign
  class; leftover count would be reported, it is 0).
- Restricting swaps to same-sign slots makes this stricter (harder
  to beat) than unrestricted tuple permutation: per-neuron E/I
  balance cannot explain a difference either, and sign can never
  disagree with the signed weight at a slot.

### `class_boundary`

Tuples permuted only within `(pre-class -> post-class, sign)`,
class = sensory / interneuron / motor role. Additionally every
class-boundary edge count (per sign) is exact, so
sensory->interneuron / interneuron->motor wiring *counts* cannot
explain a difference; only within-class-pair specific wiring is
destroyed. All `sign_preserving_degree` invariants also hold.

### `weight_only`

Topology, sign and transmitter fixed. Weight **magnitudes**
permuted within sign class (`w = sign * permuted|w|`; weights in
this extract are signed post-normalised values, so permuting raw
signed weights would flip signs and break Dale).

- Preserved exactly: topology (including the extract's own 5
  self-loops — inherited, not introduced), degrees, Dale,
  signed-weight multiset, class-boundary counts.
- Destroyed: which edge gets which magnitude. Per-post incoming
  weight sums are deliberately **not** preserved
  (post-normalisation broken): this null asks whether the specific
  weight assignment matters, given the wiring.

Legacy names: `rewire` = `sign_preserving_degree`,
`shuffle_weights` = `weight_only` (semantics corrected; old
results under those names are not comparable).

## Protocol and statistics

- Conditions (sustained, cruise warm-up 32 steps, 40 ticks x 4
  steps, mean of last 10 ticks): cruise, odor_left/right,
  vision_left/right, looming. Identical labels, injection,
  dynamics and decoder for real and null graphs.
- Decoding is **pure-connectome** (`pure_connectome=True`):
  interface steering disabled for real and null alike, otherwise
  both would share the same hand-set steering.
- Directional metrics signed so positive = expected direction:
  odor lateralisation `(turn_right-odor - turn_left-odor)/2`,
  vision lateralisation `(turn_left-vision -
  turn_right-vision)/2`, looming escape above cruise.
- Per metric: empirical one-sided
  `p = (1 + #{null >= real}) / (1 + N)`, effect size
  `z = (real - null_mean) / null_sd`, full null value list.
- "Topology-carried" requires real > 0 **and** z >= 2 **and**
  p < 0.05 (small-N live runs: p at its minimum `1/(N+1)` counts,
  labelled provisional).
- Precomputed: **N = 200 seeds per null** on MaleCNS
  (`frontend/public/null-results.json`, with connectome hash,
  seeds, protocol and reproduce command). One null graph +
  protocol run is ~1.5 s locally; the tool parallelises across
  worker processes. Live single-seed API:
  `shuffle_bench.run_null_one_seed(conn, seed, mode)` — one seed
  gives a delta and exact invariants, never a p-value.

Reproduce:

```bash
python3 tools/null_models.py --brain malecns --seeds 200 \
  --seed-start 0 --modes sign_preserving_degree,class_boundary,weight_only \
  --pure-interface-seeds 100 --lc10-seeds 50 --workers 4 \
  --out frontend/public/null-results.json
```

## Results (MaleCNS, N=200 per null)

Connectome hash `5482d216bdb9fd8f539727a75845fac9fa8a9162d50a2563b5f09c26c713c0d5`,
generated 2026-12-31, runtime 519 s (4 workers). Full null value
lists, invariants and protocol in the JSON.

| null | metric | real | null mean±sd | z | p (one-sided) | carried? |
|---|---|---:|---:|---:|---:|---|
| sign_preserving_degree | odor lateralisation | +0.0023 | +0.0244±0.2201 | −0.10 | 0.542 | **no** |
| sign_preserving_degree | vision lateralisation | +0.1665 | −0.0095±0.1178 | +1.49 | 0.065 | **no** (borderline) |
| sign_preserving_degree | looming escape − cruise | +0.3695 | +0.1068±0.0240 | +10.96 | 0.0050 | **yes** |
| class_boundary | odor lateralisation | +0.0023 | +0.0016±0.0296 | +0.02 | 0.502 | **no** |
| class_boundary | vision lateralisation | +0.1665 | +0.0008±0.0118 | +14.04 | 0.0050 | **yes** |
| class_boundary | looming escape − cruise | +0.3695 | +0.3418±0.0122 | +2.27 | 0.0149 | **yes** |
| weight_only | odor lateralisation | +0.0023 | −0.0299±0.2562 | +0.13 | 0.428 | **no** |
| weight_only | vision lateralisation | +0.1665 | +0.6726±0.4549 | −1.11 | 0.866 | **no** |
| weight_only | looming escape − cruise | +0.3695 | +0.4795±0.1969 | −0.56 | 0.716 | **no** |

(p = 0.0050 is the minimum possible at N=200: real exceeds every
null graph.)

Headline, honestly:

- **Odor lateralisation is not topology-carried under any null**
  (real +0.002, p≈0.43–0.54 everywhere). Odor approach sign
  remains interface-carried. This is the negative result; it is
  not softened anywhere in the UI copy this data feeds.
- **Looming escape is topology-carried** against both wiring
  nulls (degree z=+10.96, class-boundary z=+2.27). Note the
  class-boundary null mean (+0.342) is already close to real
  (+0.370): most of the escape component is explained by
  class-boundary structure (sensory→interneuron→motor counts),
  with a smaller specific-wiring contribution on top.
- **Vision lateralisation is carried by within-class-pair
  specific wiring** (class-boundary z=+14.04, p=0.0050) but does
  **not** clear the broader degree null (z=+1.49, p=0.065):
  degree/sign-preserving random graphs occasionally lateralise
  vision this much by chance because null turn variance is large.
  Claim supported: "vision lateralisation depends on specific
  wiring given class structure". Claim not supported: "no
  degree-matched random graph does this".
- **Nothing beats `weight_only`, and that null is weak evidence
  either way**: permuting magnitudes within sign class breaks
  post-normalisation, null dynamics scatter enormously (turn
  sd≈1.8, null vision lateralisation mean +0.67 exceeds real).
  Failure to beat it does not show weights don't matter; it shows
  this null destroys the normalisation the readout calibration
  assumes. Reported because it was run, interpreted with that
  caveat attached.

## Pure vs interface seeded success rates

Paired seeded trials (same warm-up noise sd 0.01 and stimulus peak
0.92–1.0, same activation trajectory; only the decoder differs).
Success criteria fixed before the run
(`shuffle_bench.PURE_INTERFACE_CRITERIA`): odor turn toward the
odor side with |turn| >= 0.05, vision turn away with |turn| >=
0.05, looming escape >= 0.30; mean decode total over the last 10
of 40 sustained ticks. Same thresholds both modes. This is
sustained-stimulus decode success, not free-flight behaviour.

N=100 paired seeds per condition (seed_base 20261231), in the
same JSON under `pure_vs_interface`.

| condition | pure success | interface success | pure mean command | interface mean |
|---|---:|---:|---:|---:|
| odor_left (turn ≤ −0.05) | 1/100 | 100/100 | −0.027 | −0.527 |
| odor_right (turn ≥ +0.05) | 0/100 | 100/100 | −0.022 | +0.478 |
| vision_left (turn ≥ +0.05) | 100/100 | 100/100 | +0.175 | +0.555 |
| vision_right (turn ≤ −0.05) | 100/100 | 100/100 | −0.153 | −0.533 |
| looming (escape ≥ 0.30) | 100/100 | 100/100 | +0.369 | +0.897 |

Wilson 95% CIs in the JSON (100/100 → [0.963, 1.0]; 0/100 →
[0, 0.037]; 1/100 → [0.002, 0.055]). Pure odor turn is
left-signed for odor on either side (−0.027 / −0.022), so
odor-right success is 0 by sign, not by threshold tuning; the
single pure odor-left success is noise crossing −0.05.
Vision-avoid and looming-escape succeed in pure mode on every
seed — those components are genuinely in the graph readout,
consistent with the class-boundary null results above.

## Reading the results honestly

- A metric that beats `sign_preserving_degree` but not
  `class_boundary` is carried by class-boundary wiring counts,
  not by specific within-class wiring.
- A metric that beats both topology nulls but not `weight_only`
  needs the specific weight assignment, not just the wiring
  diagram.
- Cruise-centred absolute components (cruise turn/escape) are
  **not** directional evidence: decoder baselines were calibrated
  on the real graph's cruise state, so null cruise values scatter
  around a different centre by construction. The directional
  metrics are differences and cancel that baseline.
- Null turn components have large variance because the composite
  readout gains amplify random pool side-differences; that is part
  of what the null distribution honestly shows.
- Odor steering sign remains interface-carried unless the table
  above says otherwise with p < 0.05. Do not describe it as
  connectome steering on the basis of a correct-sign mean alone.

## Code map

- `flybrain/ablations.py` — `null_graph(conn, seed, mode)`,
  `NULL_MODES`, legacy `shuffled_graph` aliases.
- `flybrain/shuffle_bench.py` — `run_shuffle_bench(...,
  mode=...)`, `run_null_one_seed`, `run_null_models`,
  `pure_vs_interface_trials`, `empirical_p`, `connectome_hash`.
- `tools/null_models.py` — parallel precompute to
  `frontend/public/null-results.json`.
- `tests/test_null_models.py` — invariant/statistic/shape tests.
