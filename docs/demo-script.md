# 60-second demo script

For interviews, hackathon judges, or anyone with one minute.
Every line below is backed by a measured number in
[measurements.md](measurements.md) / [null-models.md](null-models.md).
Do not upgrade the claims while speaking — the honesty split
*is* the project.

**Setup (before the clock):** open
<https://fly-llm-brain.vercel.app>, wait for the source plate to
read CONNECTOME (browser worker) or BACKEND CONNECTOME, and have
the START HERE panel open. If it reads REFLEX FALLBACK, say so
and wait — never demo the reflex as the connectome.

## 0–10s — What this is

> "This fly is steered by a real *Drosophila* connectome extract
> — MaleCNS v1.0, 7,998 of ~165k neurons, 327,173 edges — plus a
> hand-set interface term that I label on every tick. The top
> plate tells you which engine is steering right now. The LLM
> only translates scenarios and explains; it never steers."

## 10–25s — Threat: the chain the graph really carries

Click **Place threat trial** (Start Here step 2), drop the threat
near the fly.

> "Looming drives LPLC2 → DNp01, the giant fiber, → escape.
> Watch the causality trace split: looming escape is ~50%
> connectome. Against 200 Dale-preserving shuffled wirings this
> behaviour is topology-carried, p=0.005 — the specific wiring,
> not just degree counts, produces it."

## 25–40s — Food: the chain it does not carry

Click **Place food trial** (step 1), drop sugar to one side.

> "Odor approach works — but look at the split. Odor steering is
> mostly my interface term. I proved that against myself: under
> shuffled nulls odor lateralisation is *not* topology-carried,
> p≈0.43–0.54. The UI says so instead of hiding it."

## 40–50s — Pure toggle: remove my hand

Click **Toggle pure connectome** (step 3), place food again.

> "Pure mode zeroes the interface term — applied total exactly
> 0.0. Over 100 paired seeds, vision and looming still succeed
> 100/100; odor collapses to ~0/100. That's the falsifiable
> core: you can watch exactly which behaviours were mine."

## 50–60s — Silence DNp01 + export

Toggle pure off, click **Cut / restore DNp01** (step 4), drop
another threat, then **Copy decision story** under the trace.

> "Silencing DNp01 in-graph degrades escape latency — measured
> 1 → 11 ticks in the mission trial; sim ticks, not biological
> milliseconds. And this button copies the whole measured story
> — seed, shares, latency, outcome, honesty footer — so anyone
> can check what just happened."

## If asked "so does the brain fly it?"

> "Partly, and I can show you the percentage per command, per
> tick. Wiring is real, activity is modelled, transmitters are
> predicted, most steering sign/magnitude is the labelled
> interface term. Whole-brain projects beat me on scale; this
> one's edge is legibility — pure toggle, silence any neuron,
> shuffled controls, and a connectome share on every decision."

## Failure handling (say it, don't hide it)

- Backend waking (Render free tier, ~1 min): the browser worker
  steers meanwhile; viewer trials need the backend and the
  panel says so.
- A trial FAILS: that is a measured outcome, not a bug to
  apologise for — read the reason line aloud.
- FPS drops: quality tiers exist; 35–37 FPS was measured on an
  RTX 3050 laptop (2026-12-30). Don't claim 60.
