"""Precompute null-model results -> frontend/public/null-results.json.

Parallel per-seed null generation + pure-connectome protocol
(worker processes each load the brain once), then assembly via
flybrain.shuffle_bench so the shipped JSON shape is identical to
the sequential reference implementation. Also runs the seeded
pure-vs-interface trials and the held-out LC10a chase evaluation,
bundled into the same file with hash/seed/reproduce metadata.

Usage (from repo root):
  python3 tools/null_models.py --seeds 200 --workers 4 \
      --pure-interface-seeds 100 --lc10-seeds 50 \
      --out frontend/public/null-results.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_CONN = None
_BRAIN_SOURCE = None


def _init_worker(connections, neurons, source_label, brain_source):
    global _CONN, _BRAIN_SOURCE
    from flybrain.connectome import load_connectome
    _CONN = load_connectome(connections, neurons,
                            source_label=source_label)
    _BRAIN_SOURCE = brain_source


def _null_task(task):
    mode, seed = task
    from flybrain.ablations import null_graph
    from flybrain.shuffle_bench import _metrics, _run_conditions
    null = null_graph(_CONN, seed=seed, mode=mode)
    return mode, seed, _metrics(_run_conditions(null, _BRAIN_SOURCE))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default="malecns")
    p.add_argument("--seeds", type=int, default=200,
                   help="null seeds per mode (default 200)")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--modes", default="sign_preserving_degree,"
                   "class_boundary,weight_only")
    p.add_argument("--pure-interface-seeds", type=int, default=100)
    p.add_argument("--lc10-seeds", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="frontend/public/null-results.json")
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    from flybrain.ablations import null_graph
    from flybrain.brains import resolve_brain
    from flybrain.connectome import load_connectome
    from flybrain.experiment import run_lc10_chase_trials
    from flybrain.shuffle_bench import (
        _assemble, _run_conditions, assemble_null_results,
        pure_vs_interface_trials, shuffle_invariants)

    spec = resolve_brain(args.brain)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    brain_source = spec["brain_source"]
    reproduce = (
        f"python3 tools/null_models.py --brain {args.brain} "
        f"--seeds {args.seeds} --seed-start {args.seed_start} "
        f"--modes {args.modes} --pure-interface-seeds "
        f"{args.pure_interface_seeds} --lc10-seeds {args.lc10_seeds} "
        f"--workers {args.workers} --out {args.out}")
    print(f"{spec['source_label']}: {conn.n} neurons, {conn.edges} "
          f"edges; {args.seeds} seeds x {len(modes)} modes, "
          f"workers={args.workers}", flush=True)
    t0 = time.time()
    real_cond = _run_conditions(conn, brain_source)
    invariants = {}
    for mode in modes:
        first = null_graph(conn, seed=args.seed_start, mode=mode)
        invariants[mode] = shuffle_invariants(conn, first)
        print(f"invariants {mode}: {invariants[mode]}", flush=True)
    tasks = [(mode, s) for mode in modes
             for s in range(args.seed_start,
                            args.seed_start + args.seeds)]
    results = {mode: {} for mode in modes}
    if args.workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(spec["connections"], spec["neurons"],
                                spec["source_label"],
                                brain_source)) as pool:
            for done, (mode, seed, metrics) in enumerate(
                    pool.imap_unordered(_null_task, tasks,
                                        chunksize=2), 1):
                results[mode][seed] = metrics
                if done % 25 == 0 or done == len(tasks):
                    print(f"null {done}/{len(tasks)} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    else:
        _init_worker(spec["connections"], spec["neurons"],
                     spec["source_label"], brain_source)
        for done, task in enumerate(tasks, 1):
            mode, seed, metrics = _null_task(task)
            results[mode][seed] = metrics
            if done % 25 == 0 or done == len(tasks):
                print(f"null {done}/{len(tasks)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    per_mode = {}
    for mode in modes:
        seeds = list(range(args.seed_start,
                           args.seed_start + args.seeds))
        per_mode[mode] = _assemble(
            conn, brain_source, mode, seeds, real_cond,
            [results[mode][s] for s in seeds], invariants[mode])
        print(f"[{mode}] {per_mode[mode]['verdict']['headline']}",
              flush=True)
        for name, m in per_mode[mode]["metrics"].items():
            print(f"  {name:32s} real {m['real']:+.4f} null "
                  f"{m['null_mean']:+.4f}±{m['null_sd']:.4f} "
                  f"z={m['effect_z']} p={m['empirical_p_one_sided']}",
                  flush=True)
    pure_interface = None
    if args.pure_interface_seeds:
        print("pure vs interface trials...", flush=True)
        pure_interface = pure_vs_interface_trials(
            conn, brain_source=brain_source,
            seeds=args.pure_interface_seeds)
        for name, row in pure_interface["conditions"].items():
            print(f"  {name:14s} pure "
                  f"{row['pure']['success_rate']:.3f} interface "
                  f"{row['interface']['success_rate']:.3f}",
                  flush=True)
    bundle = assemble_null_results(
        conn, brain_source, per_mode, pure_interface,
        reproduce_cmd=reproduce,
        generated=datetime.now(timezone.utc).isoformat())
    if args.lc10_seeds:
        print("LC10a chase held-out trials...", flush=True)
        bundle["lc10_chase_held_out"] = run_lc10_chase_trials(
            conn, brain_source=brain_source, seeds=args.lc10_seeds)
        for name, row in bundle["lc10_chase_held_out"][
                "readouts"].items():
            print(f"  {name:12s} lateralisation "
                  f"{row['lateralisation']:+.4f} sign_acc "
                  f"{row['sign_accuracy']:.3f}", flush=True)
    bundle["runtime_seconds"] = round(time.time() - t0, 1)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=1) + "\n",
                   encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes) in "
          f"{bundle['runtime_seconds']}s; connectome_hash="
          f"{bundle['connectome_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
