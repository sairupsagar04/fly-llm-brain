# Interview Q&A — Fly-LLM-Brain

Answers Arc can defend line by line. Numbers are from
[measurements.md](measurements.md) and
[null-models.md](null-models.md); if a number isn't there, the
honest answer is "not measured yet."

## What did you actually build?

A simulated fly in a 3D meadow (React/Three.js) steered by a
real *Drosophila* connectome extract — MaleCNS v1.0, 7,998
neurons / 327,173 edges (≥5 synapses), CC BY 4.0 — running as a
sparse CSR rate simulation in Python (FastAPI/WebSocket) and,
since 2026-12-31, also in a browser Web Worker at parity with
Python within 1e-6. FlyWire FAFB v783 (1,447 / 23,324) is a
selectable rollback; a 108-neuron synthetic graph is a labelled
fallback only. An LLM translates text scenarios into sensory
channels and explains readouts under a grounding validator; it
never steers and the tick loop never waits on it.

## Does the connectome steer the fly?

Partly — and the UI quantifies it per command per tick. Every
payload splits turn/escape/thrust into connectome output vs a
hand-set bilateral interface term (`interface_not_connectome_
not_biology`). Measured shares (2026-12-31): vision turn
32%/28% connectome (left/right), looming escape 50% MaleCNS.
Most steering sign/magnitude is still the interface term. Anyone
claiming "the brain flies it" without that split is overselling;
I built the split so I don't have to.

## How do you know the wiring matters, vs any random graph?

Three Dale-preserving null models, N=200 each: whole
(pre, sign, transmitter) tuples permuted among same-sign slots,
so each neuron keeps its excitatory/inhibitory identity.
Empirical p = (1 + #null ≥ real)/(1 + N). Looming escape is
topology-carried (sign-preserving p=0.005, z=10.96;
class-boundary p=0.015). Vision is carried only within-class
(p=0.005), not under the broader degree null (p=0.065). Odor
lateralisation is **not** topology-carried under any null
(p≈0.43–0.54). My first shuffle scrambled sign per edge —
7,725/7,955 presynaptic neurons went mixed-sign, breaking
Dale's law — so its z=+15.8 was invalid; I replaced it and
documented the retraction in the README.

## What's the pure-connectome toggle?

It zeroes every interface steering term (applied total exactly
0.0) so only graph output drives the decoder. Over 100 paired
seeds: odor pure 1/100 + 0/100 vs interface 100/100;
vision/looming pure 100/100. It's the counterfactual control
that makes the honesty claim testable live, in one click.

## What happens if you silence the giant fiber?

DNp01 is clamped to 0 every sim step, inside propagation — its
recurrent effects are gone, not just its readout zeroed.
Escape latency degraded from 1 to 11 ticks in the mission
trial (sim ticks at 18 Hz, explicitly not biological ms; the
validation panel compares against von Reyn 2014 / Fotowat 2009
/ Ache 2019 with not-modelled rows shown). Some cut sweep
trials never escape at all — reported, not hidden.

## Why only 7,998 of ~165k neurons?

Extract scope, stated in the subtitle. I filtered MaleCNS to
named sensory/motor-relevant pools at ≥5 synapses so it runs
in a browser worker (871 KB gzip pack) and every pool is
inspectable. Whole-CNS projects (165k neurons, LIF) win on
scale; this project's edge is legibility — counterfactual
controls and a connectome share on every decision. Activity
is modelled (rate/LIF), transmitters are predicted, taste
valence/proboscis/odor→food learning (Rescorla–Wagner,
α=0.25) are labelled interface terms, not mushroom-body claims.

## Engineering details worth mentioning

- Persistent connectome state across ~18 Hz ticks; pose
  interpolation buffer so 18 Hz ticks render smoothly (the
  original shake bug); telemetry publish capped at 10 Hz;
  adaptive DPR with hysteresis.
- Worker/Python parity contract test (≤1e-6); share/replay
  links carry seed/scenario/brain/mode/engine/pure/shuffle/
  data-hash/version with fixed dt = 1/18 s.
- Decision-story export: one click copies the measured trial
  summary (seed, shares, latency, outcome) with the honesty
  footer attached, so a copied result can't outrun its caveats.
- Start-here onboarding: four viewer actions (food, threat,
  pure, silence DNp01) that falsify claims live — no scripted
  demo path; viewer trials record measured failures, no score.
- Tests: Python 240 (2 skipped), frontend 186/186 at last run;
  CI workflow prepared but must be pushed by the repo owner
  (GitHub App lacks workflows permission) — stated, not faked.
- Bundle: main JS 336 kB (108 kB gzip) after lazy-loading the
  neuron lab/graph panels; 3D scene is a separate lazy chunk
  (964 kB, 264 kB gzip). Measured FPS 35–37 on an RTX 3050
  laptop — not claimed as 60.

## What would you do next?

Raise the connectome share where it's honestly raisable (real
optic-column vision readout — the LC10a→AOTU025→DNa02 audit
found ipsilateral paths, Σw +0.77/+0.71, DNa02 lateralisation
+0.352 sign-correct 100/100, kept opt-in until it beats the
default on held-out seeds), a recorded demo GIF (current one
is generated-from-sim and labelled), and multi-fly interaction.
Each gated on held-out measurement, same as the null models.
