"""Real vs degree-preserving-shuffled connectome benchmark.

Question: does the loaded extract's *specific wiring* produce the
steering/escape components, or would any graph with the same
degree sequence and weight multiset do as well? Each control
graph permutes presynaptic endpoints across edge slots (weights,
signs and transmitters stay with the postsynaptic slot, exactly
like ``ablations.shuffled_graph(mode="rewire")``), then repairs
self-loops / duplicate pairs by endpoint swaps. Invariants, all
exact and verified in the result payload:

- in-degree of every neuron preserved
- out-degree of every neuron preserved
- weight multiset preserved (and per-post incoming weight set)
- edge count preserved; no self-loops, no duplicate pairs

What the null destroys: which neurons connect to which, and
Dale consistency of a presynaptic neuron (sign stays with the
post slot). Sensory/motor labels, channel injection, dynamics
and the decoder are identical for real and shuffled graphs, and
decoding is PURE-connectome (interface steering terms disabled)
-- with interface terms on, real and shuffled would share the
same hand-set steering and the comparison would be meaningless.

Conditions (sustained channels, cruise warm-up, mean of the last
ticks): cruise, odor_left/right, vision_left/right, looming.
Directional scores are signed so positive = the biologically
expected direction (odor approach, vision avoid, looming escape
above cruise). The verdict is generated from the numbers: a
metric whose real value sits inside the shuffled distribution is
reported as NOT topology-carried in this extract/readout, however
inconvenient. This is an internal control on a subcircuit
extract + abstract dynamics, not biological validation.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics

from .connectome import (Connectome, sensory_from_channels, simulate)
from .decoder import (EXCITATORY_GAIN, RATE_INHIBITORY_GAIN,
                      decode_calibrated)

CRUISE = {"vision_center": 0.255}
CONDITIONS = {
    "cruise": dict(CRUISE),
    "odor_left": {**CRUISE, "odor_left": 1.0},
    "odor_right": {**CRUISE, "odor_right": 1.0},
    "vision_left": {**CRUISE, "vision_left": 1.0},
    "vision_right": {**CRUISE, "vision_right": 1.0},
    "looming": {**CRUISE, "looming": 1.0},
}
WARMUP_STEPS = 32
TICKS = 40
STEPS_PER_TICK = 4
MEASURE_LAST_TICKS = 10
DEFAULT_SEEDS = 20


# ---------------------------------------------------------------- shuffle
def degree_preserving_shuffle(conn: Connectome, seed=0) -> Connectome:
    """Seeded configuration-model shuffle with exact invariants.

    Numpy path: permute presynaptic endpoints, vectorised
    duplicate/self-loop detection, swap repair. Stdlib fallback:
    ``ablations.shuffled_graph(mode="rewire")`` (same invariants,
    slower). The returned graph shares the neuron list; its
    ``load_report`` is copied and stamped as a shuffle control so
    it can never be mistaken for the real extract downstream.
    """
    try:
        import numpy as np
    except ImportError:
        from .ablations import shuffled_graph
        out = shuffled_graph(conn, seed=seed, mode="rewire")
        out.source_label = conn.source_label + \
            f" [degree-preserving shuffle seed={seed}]"
        return out
    rng = np.random.default_rng(int(seed))
    post = np.repeat(np.arange(conn.n),
                     np.diff(np.asarray(conn.indptr, dtype=np.int64)))
    pre = rng.permutation(np.asarray(conn.indices, dtype=np.int64))
    # Bad slots: self-loops and duplicate (post, pre) pairs beyond
    # the first occurrence.
    code = post * np.int64(conn.n) + pre
    _uniq, first_idx = np.unique(code, return_index=True)
    good_mask = np.zeros(len(pre), dtype=bool)
    good_mask[first_idx] = True
    good_mask &= post != pre
    pairs = set(code[good_mask].tolist())
    bad = np.flatnonzero(~good_mask).tolist()
    post_l, pre_l = post.tolist(), pre.tolist()
    n = conn.n
    for i in bad:
        # Swap pre endpoints with a random good donor edge j until
        # both resulting pairs are new and non-self. Density is
        # low (327k pairs of 64M possible on MaleCNS), so a few
        # attempts suffice; the bound only guards pathological
        # tiny/dense graphs, where leftover duplicates are counted
        # honestly by shuffle_invariants instead of looping.
        for _attempt in range(200):
            j = int(rng.integers(0, len(pre_l)))
            if j == i or post_l[j] == post_l[i] \
                    or pre_l[j] == pre_l[i]:
                continue
            new_i = post_l[i] * n + pre_l[j]
            new_j = post_l[j] * n + pre_l[i]
            if post_l[i] == pre_l[j] or post_l[j] == pre_l[i]:
                continue
            if new_i in pairs or new_j in pairs or new_i == new_j:
                continue
            pairs.discard(post_l[j] * n + pre_l[j])
            pairs.add(new_i)
            pairs.add(new_j)
            pre_l[i], pre_l[j] = pre_l[j], pre_l[i]
            break
    report = dict(conn.load_report)
    report["shuffle_control"] = {
        "seed": int(seed),
        "kind": "degree_preserving_endpoint_permutation",
        "note": "weights/signs stay with postsynaptic slot; "
                "specific wiring and Dale consistency destroyed",
    }
    out = Connectome(
        list(conn.neurons), list(conn.indptr), pre_l,
        list(conn.weights),
        conn.source_label + f" [degree-preserving shuffle seed={seed}]",
        report, signs=list(conn.signs),
        transmitters=list(conn.transmitters))
    return out


def shuffle_invariants(real: Connectome, shuffled: Connectome) -> dict:
    """Exact invariant check real vs shuffled (all must hold)."""
    def indeg(c):
        return [c.indptr[i + 1] - c.indptr[i] for i in range(c.n)]

    def outdeg(c):
        out = [0] * c.n
        for pre in c.indices:
            out[pre] += 1
        return out

    def pairs(c):
        seen, dup, self_loops = set(), 0, 0
        for post in range(c.n):
            for k in range(c.indptr[post], c.indptr[post + 1]):
                pre = c.indices[k]
                if pre == post:
                    self_loops += 1
                if (post, pre) in seen:
                    dup += 1
                seen.add((post, pre))
        return dup, self_loops

    dup, self_loops = pairs(shuffled)
    return {
        "neurons_equal": real.n == shuffled.n,
        "edges_equal": real.edges == shuffled.edges,
        "in_degree_preserved": indeg(real) == indeg(shuffled),
        "out_degree_preserved": outdeg(real) == outdeg(shuffled),
        "weight_multiset_preserved":
            sorted(real.weights) == sorted(shuffled.weights),
        "duplicate_pairs": dup,
        "self_loops": self_loops,
    }


# ---------------------------------------------------------------- protocol
def _channel_indices(conn):
    return {ch: [conn.index[i]
                 for i in sensory_from_channels(conn, {ch: 1.0})]
            for ch in ("vision_center", "vision_left",
                       "vision_right", "odor_left", "odor_right",
                       "looming")}


def _run_conditions(conn, brain_source):
    """Pure-connectome components per condition (steady mean).

    Numpy/CSR engine when available (MaleCNS-scale), stdlib
    ``simulate`` otherwise; same update rule, gains and decoder.
    """
    try:
        import numpy as np
        from scipy import sparse
    except ImportError:
        return _run_conditions_stdlib(conn, brain_source)
    weights = np.asarray(conn.weights, dtype=float)
    weights = np.where(weights >= 0, weights * EXCITATORY_GAIN,
                       weights * RATE_INHIBITORY_GAIN)
    W = sparse.csr_matrix(
        (weights, np.asarray(conn.indices),
         np.asarray(conn.indptr)), shape=(conn.n, conn.n))
    ch_idx = {ch: np.asarray(idx, dtype=int)
              for ch, idx in _channel_indices(conn).items()}
    motor_idx, side_idx = {}, {}
    for neuron in conn.by_role("motor"):
        i = conn.index[neuron.id]
        motor_idx.setdefault(neuron.action or neuron.name
                             or neuron.id, []).append(i)
        side_idx.setdefault(
            f"{neuron.action or neuron.name or neuron.id}:"
            f"{neuron.side or 'unknown'}", []).append(i)
    motor_idx = {k: np.asarray(v, dtype=int)
                 for k, v in motor_idx.items()}
    side_idx = {k: np.asarray(v, dtype=int)
                for k, v in side_idx.items()}

    def inp_for(channels):
        inp = np.zeros(conn.n)
        for ch, v in channels.items():
            idx = ch_idx.get(ch)
            if idx is not None and len(idx):
                inp[idx] = np.maximum(inp[idx],
                                      max(0.0, min(1.0, float(v))))
        return inp

    def step(a, inp, steps):
        for _ in range(steps):
            a = 0.35 * a + 0.65 * np.tanh(1.6 * (inp + W @ a))
        return a

    warm = step(np.zeros(conn.n), inp_for(CRUISE), WARMUP_STEPS)
    out = {}
    for name, channels in CONDITIONS.items():
        a = warm.copy()
        inp = inp_for(channels)
        rows = []
        for tick in range(TICKS):
            a = step(a, inp, STEPS_PER_TICK)
            if tick >= TICKS - MEASURE_LAST_TICKS:
                pop = {k: float(a[idx].mean()) if len(idx) else 0.0
                       for k, idx in motor_idx.items()}
                side = {k: float(a[idx].mean()) if len(idx) else 0.0
                        for k, idx in side_idx.items()}
                d = decode_calibrated(
                    pop, channels, brain_source=brain_source,
                    mode="rate", population_by_side=side,
                    pure_connectome=True)
                rows.append({
                    "turn": d["components"]["turn"]["connectome"],
                    "escape": d["components"]["escape"]["connectome"],
                    "thrust": d["components"]["thrust"]["connectome"],
                })
        out[name] = {k: statistics.fmean(r[k] for r in rows)
                     for k in rows[0]}
    return out


def _run_conditions_stdlib(conn, brain_source):
    warm = simulate(conn, sensory_from_channels(conn, CRUISE),
                    steps=WARMUP_STEPS,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=RATE_INHIBITORY_GAIN)
    out = {}
    for name, channels in CONDITIONS.items():
        act = list(warm.final)
        rows = []
        for tick in range(TICKS):
            sim = simulate(
                conn, sensory_from_channels(conn, channels),
                steps=STEPS_PER_TICK, initial=act,
                excitatory_gain=EXCITATORY_GAIN,
                inhibitory_gain=RATE_INHIBITORY_GAIN)
            act = list(sim.final)
            if tick >= TICKS - MEASURE_LAST_TICKS:
                d = decode_calibrated(
                    sim.motor_population_readout(conn), channels,
                    brain_source=brain_source, mode="rate",
                    population_by_side=sim.motor_population_by_side(conn),
                    pure_connectome=True)
                rows.append({
                    "turn": d["components"]["turn"]["connectome"],
                    "escape": d["components"]["escape"]["connectome"],
                    "thrust": d["components"]["thrust"]["connectome"],
                })
        out[name] = {k: statistics.fmean(r[k] for r in rows)
                     for k in rows[0]}
    return out


def _metrics(cond: dict) -> dict:
    """Directional scores; positive = expected direction."""
    return {
        "odor_lateralisation":
            (cond["odor_right"]["turn"]
             - cond["odor_left"]["turn"]) / 2.0,
        "odor_turn_left": cond["odor_left"]["turn"],
        "odor_turn_right": cond["odor_right"]["turn"],
        "vision_lateralisation":
            (cond["vision_left"]["turn"]
             - cond["vision_right"]["turn"]) / 2.0,
        "vision_turn_left": cond["vision_left"]["turn"],
        "vision_turn_right": cond["vision_right"]["turn"],
        "looming_escape_above_cruise":
            cond["looming"]["escape"] - cond["cruise"]["escape"],
        "cruise_turn": cond["cruise"]["turn"],
        "cruise_escape": cond["cruise"]["escape"],
        "cruise_thrust": cond["cruise"]["thrust"],
        "looming_thrust_above_cruise":
            cond["looming"]["thrust"] - cond["cruise"]["thrust"],
    }


# Metrics where a positive real value is the expected direction and
# "topology-carried" requires beating the shuffled distribution.
_DIRECTIONAL = ("odor_lateralisation", "vision_lateralisation",
                "looming_escape_above_cruise")


def _summarise(real: float, shuffled: list[float]) -> dict:
    mean = statistics.fmean(shuffled)
    sd = statistics.stdev(shuffled) if len(shuffled) > 1 else 0.0
    z = (real - mean) / sd if sd > 0 else None
    pct = (sum(1 for v in shuffled if v <= real)
           / len(shuffled)) if shuffled else None
    return {
        "real": round(real, 6),
        "shuffled_mean": round(mean, 6),
        "shuffled_sd": round(sd, 6),
        "shuffled_min": round(min(shuffled), 6) if shuffled else None,
        "shuffled_max": round(max(shuffled), 6) if shuffled else None,
        "effect_z": round(z, 3) if z is not None else None,
        "real_percentile_vs_shuffled":
            round(pct, 3) if pct is not None else None,
        "n_seeds": len(shuffled),
    }


def _verdict(metrics: dict) -> dict:
    """Honest verdict generated from the numbers, per metric."""
    per = {}
    carried, not_carried = [], []
    for name in _DIRECTIONAL:
        m = metrics[name]
        z = m["effect_z"]
        # Carried = correct sign AND outside the shuffled bulk
        # (|z| >= 2). Anything else is reported as not carried,
        # including a correct-sign value inside the null range.
        ok = bool(m["real"] > 0 and z is not None and z >= 2.0)
        per[name] = {
            "topology_carried": ok,
            "reading": (
                f"real {m['real']:+.4f} vs shuffled "
                f"{m['shuffled_mean']:+.4f}±{m['shuffled_sd']:.4f} "
                f"(z={z:+.2f}, percentile "
                f"{m['real_percentile_vs_shuffled']:.2f})"
                if z is not None else
                f"real {m['real']:+.4f}; shuffled sd 0"),
        }
        (carried if ok else not_carried).append(name)
    if carried and not_carried:
        headline = (
            "mixed: " + ", ".join(carried) + " exceed(s) the "
            "degree-preserving shuffled controls; "
            + ", ".join(not_carried) + " do(es) not -- that "
            "steering is not carried by this extract's specific "
            "wiring under this readout and remains "
            "interface-carried in calibrated mode")
    elif carried:
        headline = ("all directional metrics exceed the "
                    "degree-preserving shuffled controls in this "
                    "extract/readout")
    else:
        headline = ("no directional metric exceeds the "
                    "degree-preserving shuffled controls; the "
                    "readout components are explained by degree/"
                    "weight structure + labels, not specific "
                    "wiring, in this extract")
    return {"headline": headline, "per_metric": per,
            "criterion": "real > 0 (expected direction) and "
                         "effect_z >= 2 vs shuffled mean/sd"}


def run_shuffle_bench(conn, brain_source="malecns",
                      seeds=DEFAULT_SEEDS, seed_start=0,
                      progress=None) -> dict:
    """Real vs ``seeds`` shuffled graphs over all conditions."""
    seeds = int(seeds)
    if seeds < 2:
        raise ValueError("seeds >= 2 for mean/sd")
    real_cond = _run_conditions(conn, brain_source)
    real_metrics = _metrics(real_cond)
    shuffled_metrics = []
    invariants = None
    for s in range(seed_start, seed_start + seeds):
        shuffled = degree_preserving_shuffle(conn, seed=s)
        if invariants is None:
            invariants = shuffle_invariants(conn, shuffled)
        shuffled_metrics.append(
            _metrics(_run_conditions(shuffled, brain_source)))
        if progress is not None:
            progress(len(shuffled_metrics), seeds)
    metrics = {
        name: _summarise(real_metrics[name],
                         [m[name] for m in shuffled_metrics])
        for name in real_metrics
    }
    return {
        "kind": "real_vs_degree_preserving_shuffled_pure_connectome",
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "neurons": conn.n,
        "edges": conn.edges,
        "seeds": list(range(seed_start, seed_start + seeds)),
        "protocol": {
            "conditions": CONDITIONS,
            "warmup_steps_cruise": WARMUP_STEPS,
            "ticks": TICKS,
            "steps_per_tick": STEPS_PER_TICK,
            "measure_last_ticks_mean": MEASURE_LAST_TICKS,
            "decoder": "decode_calibrated(pure_connectome=True) "
                       "connectome components only; interface "
                       "steering disabled for real AND shuffled",
            "shuffle": "presynaptic endpoint permutation + "
                       "self-loop/duplicate swap repair; weights/"
                       "signs stay with postsynaptic slot",
        },
        "invariants_first_seed": invariants,
        "real_conditions": {
            k: {kk: round(vv, 6) for kk, vv in v.items()}
            for k, v in real_cond.items()},
        "metrics": metrics,
        "verdict": _verdict(metrics),
        "honesty": "Internal control on a subcircuit extract with "
                   "abstract rate dynamics and labelled readout "
                   "calibration. Beating the shuffle shows the "
                   "specific wiring matters for that component "
                   "in this system; it is not biological "
                   "validation, and failing to beat it means "
                   "that component must not be described as "
                   "connectome steering.",
    }


def shuffle_bench_summary(result: dict | None,
                          status: str = "done") -> dict:
    """Compact /health summary (full result via endpoint/CLI)."""
    if result is None:
        return {"status": status, "verdict": None,
                "note": "not run yet; GET /shuffle_bench or WS "
                        "{type: run_shuffle_bench} starts it "
                        "(cached per brain/seeds)"}
    return {
        "status": status,
        "brain_source": result["brain_source"],
        "seeds": len(result["seeds"]),
        "metrics": {
            name: result["metrics"][name]
            for name in _DIRECTIONAL},
        "verdict": result["verdict"]["headline"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="flybrain.shuffle_bench",
        description="Real vs degree-preserving-shuffled "
                    "connectome benchmark (pure-connectome decode)")
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default=None)
    p.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--json", action="store_true",
                   help="full JSON result (default: summary table)")
    args = p.parse_args(argv)
    from .brains import resolve_brain
    from .connectome import load_connectome
    spec = resolve_brain(args.brain)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    result = run_shuffle_bench(
        conn, brain_source=spec["brain_source"], seeds=args.seeds,
        seed_start=args.seed_start,
        progress=lambda d, t: print(f"seed {d}/{t}", flush=True)
        if not args.json else None)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"{spec['source_label']}: {conn.n} neurons, "
          f"{conn.edges} edges, {args.seeds} shuffled seeds")
    print(f"invariants (seed {args.seed_start}): "
          f"{result['invariants_first_seed']}")
    for name, m in result["metrics"].items():
        print(f"{name:32s} real {m['real']:+.4f}  shuffled "
              f"{m['shuffled_mean']:+.4f}±{m['shuffled_sd']:.4f}  "
              f"z={m['effect_z']}  pct="
              f"{m['real_percentile_vs_shuffled']}")
    print("verdict:", result["verdict"]["headline"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
