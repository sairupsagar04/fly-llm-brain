# Fly-LLM-Brain

### 7,998 of ~165k neurons: a MaleCNS v1.0 extract, not the whole fly brain

A simulated fly in a 3D meadow, steered by a real *Drosophila*
connectome extract — with every tick splitting **connectome output
vs hand-set interface term**, so you can see exactly how much of
each decision the graph actually made. An LLM translates scenarios
to sensory channels and explains readouts; it never steers.

![Animated top-down trace generated from the simulation (not a screen recording)](docs/demo-placeholder.svg)

*Generated-from-sim animation, labelled as such: rendered headlessly
with PIL from a real MaleCNS session trace (fly path + sugar +
predator, top-down). It is **not** a screen recording of the 3D
frontend — a recorded demo GIF still belongs here. The earlier
placeholder diagram is at
[docs/demo-placeholder.svg](docs/demo-placeholder.svg).*

> **Real vs interface — the one box to read**
>
> | Real (from data) | Interface / modelled (hand-set, labelled) |
> |---|---|
> | Wiring + synapse counts of the extract; cell types/sides | Bilateral steering term (`interface_not_connectome_not_biology`) — most steering sign/magnitude |
> | Named pools (LPLC2, LC4, DNp01, DNa, ORN, gustatory) | Taste valence, proboscis drive, odor→food learning (Rescorla–Wagner) |
> | DNp01 silencing removes its recurrent effects in-graph | Rate/LIF dynamics, decoder gains/calibration, body physics, sensing geometry |
> | Neurotransmitter *predictions* (not measurements) | LLM scenario→channel mapping (interpretation, never steering) |
>
> Every payload splits each command into connectome vs interface
> shares. Where the interface share is high, it — not the graph —
> dominates, and the UI says so.

**Live demo:** frontend on Vercel (`fly-llm-brain.vercel.app`),
backend on Render (`fly-llm-brain-api.onrender.com`, free tier —
first request after idle can take ~1 minute to wake). If the
backend is unreachable the page falls back to a labelled browser
reflex/MLP hybrid that is **not** the connectome, and says so.

## What it does

- **Place stimuli, watch decisions:** drop food, bitter, a threat
  or an obstacle anywhere; the causality HUD traces sensor →
  named neuron pools (with counts) → connectome/interface split →
  motor command, every tick. Viewer trials record measured
  failures (timeout, no response, contact) with numbers. No score.
- **Giant-fiber cut, true silencing:** `set_gf_cut` clamps the
  DNp01 neurons to 0 every sim step (merged with your own silenced
  set), so recurrent effects are gone — not readout zeroing. The
  escape mission's trial 2 uses the same wiring. (The offline sweep
  in `experiment.py` is a separate path; see docs/guide.md.)
- **Conflict + chase missions:** predator and sugar at once, with
  the measured choice logged (escape vs feed); and a moving dot
  (client-movable via `set_moving_dot`) that drives vision only.
- **Share/replay:** fixed dt = 1/18 s, session export/import
  (JSON/CSV) carrying seed, scenario, brain, mode, data hash and
  git SHA — see docs/guide.md.
- **Two real brains:** MaleCNS v1.0 male-CNS extract (default,
  7,998 neurons / 327,173 edges) and FlyWire FAFB v783
  (1,447 / 23,324, `--brain flywire`), plus a labelled synthetic
  fallback (108 neurons). Rate dynamics by default, LIF spiking
  as an option, persistent state across ~18 Hz ticks.
- **Second fly (Social toggle, worker engine):** a companion fly
  steered by a second state of the same MaleCNS worker graph at
  half tick rate, with modelled conspecific odor/vision sensing
  between the bodies (labelled; no social circuit claimed) and a
  performance guard that sheds it if worker ticks stay over
  budget.
- **Honesty panels:** "What I made up" lists real wiring vs
  hand-set terms; taste valence, proboscis and odor→food learning
  (Rescorla–Wagner) are modelled interface terms, labelled as such.

## Architecture

![Architecture diagram](docs/architecture.svg)

Python (`flybrain/`) owns sensing, connectome, decoder and body in
live mode; the React/Three.js frontend (`frontend/`) renders and
places stimuli over a WebSocket. The LLM (local Ollama, or the
Inferway free lane hosted) is async/event-driven only — the tick
loop never waits on it, and offline means "LLM offline", never
fabricated reasoning. Full detail: [docs/guide.md](docs/guide.md).

## Quickstart (3 commands)

```bash
python -m flybrain.cli --no-llm "looming shadow"   # CLI, stdlib only
pip install -r requirements-server.txt && python3 -m flybrain.server --no-llm  # backend :8000
cd frontend && npm install && npm run dev          # frontend :5173
```

Tests: `python -m unittest discover -s tests -v` and
`cd frontend && npm test && npm run build`. With Ollama running
(`ollama pull qwen2.5-coder:3b`), drop `--no-llm` for LLM scenario
translation/explanation. Hosted (Vercel + Render + Inferway) steps
are in [docs/guide.md](docs/guide.md#hosted-path-vercel-frontend--render-backend--inferway-llm).

## Pipeline

`stimulus (placed/mission/client dot) → sensing (world.py) →
sensory channels → connectome propagation (rate/LIF, silencing
applied in-graph) → population readout → decoder (connectome +
labelled interface term, shares reported) → command filter →
body (fixed dt 1/18) → causality HUD / mission scoring`.
The LLM sits beside this loop (async translate/explain only).

## Measured summary (details + dates in docs/measurements.md)

| Claim | Measured |
|---|---|
| MaleCNS parity (persistent ticks, inhibitory_gain 0.6) | rate cruise escape 0.000 / looming 0.949; spiking 0.015 / 0.982; tick medians ~3.5 ms rate / ~17 ms spiking (55.6 ms budget) |
| Giant-fiber cut (MaleCNS, re-measured 2026-12-31) | median latency intact→cut 1→5 … 6→no escape ticks by ramp speed; interface delta exactly 0.000 |
| Vision-turn connectome share (2026-12-31) | 0.3%/7.3% → 32%/28% (left/right) via evoked composite readout |
| Looming-escape connectome share (2026-12-31) | 42% → 50% MaleCNS; 30% → 38% FlyWire; cruise escape stays 0.000 |
| Odor turn | share ~5%, sign still interface. 2027-01-02 pre-registered audit: ALPN/ALLN pools lateralise one-sided odor (held-out 100/100, Dale-null p=0.0099) but fail bilateral gradients, so no steering adoption — ALPN is a trace pool (docs/odor-lateralisation-audit.md) |
| Taste pool | real 211-neuron MaleCNS gustatory pool, mean 0.237 cruise → 0.973 at taste=1; valence/proboscis modelled |

Pinned sensitivity summary (rate, filtered, connectome +
interface; `tests/test_sensitivity.py` fails if these drift from
a fresh measurement — full table/protocol in measurements.md):

| condition | turn | thrust | escape |
|---|---|---|---|
| cruise tonic | -0.006 | 0.162 | 0.000 |
| odor left strong | -0.427 | 0.362 | 0.000 |
| odor right strong | +0.533 | 0.434 | 0.000 |
| vision left strong | +0.411 | 0.278 | 0.000 |
| vision right strong | -0.432 | 0.257 | 0.000 |
| looming world channels | -0.201 | 0.800 | 0.884 |

Spiking spot value, same protocol: odor-left turn -0.451
(~100% interface term — DNa pools do not spike under odor/vision).

Full logs, protocols and superseded tables:
[docs/measurements.md](docs/measurements.md). Odor deep dive:
[docs/odor-lateralisation-audit.md](docs/odor-lateralisation-audit.md);
optic-column audit: [docs/optic-audit.md](docs/optic-audit.md);
bundle/perf budget: [docs/perf-budget.md](docs/perf-budget.md).
Presenting it?
[docs/demo-script.md](docs/demo-script.md) (60-second script) and
[docs/interview-qa.md](docs/interview-qa.md) — same numbers,
same honesty limits, no upgraded claims. First visit: the
START HERE panel walks four falsifiable viewer actions (place
food, place threat, pure-connectome toggle, silence DNp01);
the causality HUD copies/downloads a measured decision story
(seed, shares, latency, outcome, honesty footer).

**Reproduce each published number:**

| Number above | Command |
|---|---|
| Sensitivity table / shares | `python -m unittest tests.test_sensitivity tests.test_improvements_round1 -v` |
| Giant-fiber latency (live cut) | `python -m unittest tests.test_missions tests.test_share_replay -v` (escape mission, DNp01 silenced in-graph) |
| Parity / tick medians | `python -m unittest tests.test_parity_contract -v`; tick ms in `/health` |
| Taste pool means | `python -m unittest tests.test_improvements_round1 -v` |
| Load/validation counts | `python -m flybrain.cli --validate` |
| Real vs null models (N=200/null, Dale-preserving) | Looming escape topology-carried (sign-preserving p=0.005, z=10.96; class-boundary p=0.015); vision carried only within-class (p=0.005) not broader null (p=0.065); **odor not topology-carried under any null** (p≥0.43); weight-only all fail (caveat in docs). Pure vs interface 100 seeds: odor pure 1/100+0/100 vs interface 100/100, vision/looming pure 100/100. [docs/null-models.md](docs/null-models.md), reproduce: `python tools/null_models.py` |

## Honest limits — read before quoting anything

- **The connectome does not steer alone.** Most steering
  sign/magnitude is a labelled hand-set bilateral interface term
  (`interface_not_connectome_not_biology` in code, `/health` and
  every payload). Where the interface share is high, it — not the
  graph — dominates, and the UI says so.
- Dynamics are a rate/LIF **abstraction** (no neuromodulation, no
  axonal delays, unfitted parameters); readouts are not biological
  measurements. Latencies are 18 Hz sim ticks, not biological ms.
- Neurotransmitters are **predictions**; sensory/motor action
  labels are a documented simulator-interface heuristic, not
  measured function for every neuron. MaleCNS is male CNS data —
  do not mix silently with female FlyWire FAFB.
- Browser fallback ≠ connectome, and it is not a perfect mirror:
  `tests/test_parity_contract.py` pins the shared constants and
  the known divergences (vision-ray slope 0.55 Python vs 0.06
  browser, odor pooling cap, sector sensing) so they cannot drift
  silently.
- Benchmarks are internal consistency checks, not biological
  validation. LLM modality mapping is interpretation, not measured
  receptor activity.

## Docs

- [docs/measurements.md](docs/measurements.md) — measurement &
  honesty log (moved from the old long README, verbatim, dated)
- [docs/guide.md](docs/guide.md) — run modes, live bridge API,
  layout, sign semantics, frontend, hosted deploy
- [DATA_LICENSE.md](DATA_LICENSE.md) — data licences & citations
- [docs/ci.yml.txt](docs/ci.yml.txt) — copy of the CI workflow
  (see below)
- [docs/PLAYTEST_REPORT_2026-12-28.md](docs/PLAYTEST_REPORT_2026-12-28.md)
  and [docs/UPGRADE_PLAN.md](docs/UPGRADE_PLAN.md) — lab notebook /
  plan, moved out of the repo root (historical; numbers there are
  superseded by docs/measurements.md where they differ)

## CI

`.github/workflows/ci.yml` runs the Python suite (incl. the
parity contract), frontend vitest, and `tsc -b && vite build`.
**Prepared, not yet active:** the Muse GitHub App installation
for this repo has no `workflows` permission, so Arc must push the
workflow file himself (web UI or local git) for CI to start. The
identical copy at `docs/ci.yml.txt` survives a push that drops
`.github/`. No CI badge until a run is actually green.

## Licence

Split licence — code and data differ:

- **Code & docs: MIT** ([LICENSE](LICENSE)), Copyright (c) 2026
  Kunuku Sai Rup Sagar. *Assumption stated 2026-12-31: this is
  Arc's project and MIT is the intended code licence; replace
  `LICENSE` if Arc wants otherwise.*
- **MaleCNS extract (`data-malecns/`): CC BY 4.0** (attribution;
  cite Berg et al., *Cell* 2026).
- **FlyWire extract (`data-flywire/`): CC BY-NC 4.0**
  (attribution, **non-commercial only** — the MIT code licence
  does not grant commercial rights over this extract).
- **Synthetic sample (`data/`):** no external licence; covered by
  the MIT code licence.

See [DATA_LICENSE.md](DATA_LICENSE.md) for provenance, checksums
and full citations.
