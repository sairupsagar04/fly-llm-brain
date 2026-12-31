"""Real vs null-model connectome benchmark + pure/interface trials.

Question: does the loaded extract's *specific wiring* produce the
steering/escape components, or would a graph with the same degree,
sign, class-boundary or weight structure do as well? Three null
modes (``flybrain.ablations.null_graph``, docs/null-models.md):

- ``sign_preserving_degree``: whole ``(pre, sign, transmitter)``
  tuples permuted among same-sign post slots. In/out degree,
  per-post E/I in-degree, per-post signed-weight profile, sign and
  transmitter counts exact; Dale consistency exact (a neuron emits
  one sign/transmitter in the null exactly as in the real graph).
  Destroyed: which neurons connect to which.
- ``class_boundary``: tuples permuted only within
  (pre-class -> post-class, sign), class = sensory/interneuron/
  motor. Additionally every class-boundary edge count exact.
- ``weight_only``: topology/sign/transmitter fixed, weight
  magnitudes permuted within sign class. Signed-weight multiset
  exact; per-post weight sums deliberately not preserved.

(Pre-2026-12-31 the shuffle permuted ``pre`` alone, leaving sign
with the post slot and breaking Dale in the control; results from
that version are not comparable.)

Sensory/motor labels, channel injection, dynamics and the decoder
are identical for real and null graphs, and decoding is
PURE-connectome (interface steering disabled) -- with interface
terms on, real and null would share the same hand-set steering and
the comparison would be meaningless.

Statistics: per metric, empirical one-sided p =
``(1 + #{null >= real}) / (1 + N)`` (directional metrics are signed
so positive = expected direction), effect size z =
``(real - null_mean) / null_sd``, plus the full null value list.
"Topology-carried" requires real > 0 AND z >= 2 AND p < 0.05.
Negative results are reported as not carried, however
inconvenient. Precomputed MaleCNS results (N>=200 per null) ship in
``frontend/public/null-results.json``; ``run_null_one_seed`` is the
live single-seed API (one seed gives a delta, never a p-value).

``pure_vs_interface_trials`` runs seeded sustained-stimulus trials
paired across pure vs calibrated (interface) decoding on the same
activation trajectory, with pre-registered success criteria
(``PURE_INTERFACE_CRITERIA``).

This is an internal control on a subcircuit extract + abstract
dynamics, not biological validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter

from .ablations import NULL_MODES, canonical_null_mode, null_graph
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
DEFAULT_MODE = "sign_preserving_degree"


def connectome_hash(conn: Connectome) -> str:
    """Stable sha256 over neurons + CSR arrays (provenance stamp)."""
    h = hashlib.sha256()
    for n in conn.neurons:
        h.update(f"{n.id}\0{n.name}\0{n.role}\0{n.side}\0"
                 f"{n.modality}\0{n.action}\0{n.neurotransmitter}\n"
                 .encode())
    h.update(json.dumps(conn.indptr).encode())
    h.update(json.dumps(conn.indices).encode())
    h.update(json.dumps([round(w, 12) for w in conn.weights]).encode())
    h.update(json.dumps(conn.signs).encode())
    h.update(json.dumps(conn.transmitters).encode())
    return h.hexdigest()


# ---------------------------------------------------------------- shuffle
def degree_preserving_shuffle(conn: Connectome, seed=0,
                              mode=DEFAULT_MODE) -> Connectome:
    """Seeded null graph (default: sign-preserving degree null).

    Kept name for existing callers; ``mode`` selects any of
    ``NULL_MODES``. See ``ablations.null_graph`` for invariants.
    """
    return null_graph(conn, seed=seed, mode=mode)


def shuffle_invariants(real: Connectome, shuffled: Connectome) -> dict:
    """Exact invariant check real vs null graph.

    Mode-dependent fields are reported for every mode so a reader
    can see what a given null does and does not preserve:
    ``topology_preserved`` is True only for weight_only;
    ``class_boundary_counts_preserved`` only for class_boundary
    (and trivially weight_only); ``per_post_weight_profile_preserved``
    is False for weight_only by design. ``duplicate_pairs`` /
    ``self_loops`` count the null graph; the real extract itself
    carries 5 self-loops on MaleCNS, reported as
    ``real_self_loops`` so weight_only (topology fixed) is not
    misread as introducing them.
    """
    def post_list(c):
        post = []
        for p in range(c.n):
            post.extend([p] * (c.indptr[p + 1] - c.indptr[p]))
        return post

    def outdeg(c):
        out = [0] * c.n
        for pre in c.indices:
            out[pre] += 1
        return out

    def dale_map(c):
        d = {}
        for post in range(c.n):
            for k in range(c.indptr[post], c.indptr[post + 1]):
                d.setdefault(c.indices[k], set()).add(
                    (c.signs[k], c.transmitters[k]))
        return d

    def dup_self(c):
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

    def class_counts(c):
        roles = [n.role for n in c.neurons]
        post = post_list(c)
        return Counter((roles[c.indices[k]], roles[post[k]],
                        c.signs[k]) for k in range(c.edges))

    def per_post_weights(c):
        return [sorted(c.weights[c.indptr[i]:c.indptr[i + 1]])
                for i in range(c.n)]

    dup, self_loops = dup_self(shuffled)
    _rdup, real_self = dup_self(real)
    real_dale, null_dale = dale_map(real), dale_map(shuffled)
    return {
        "neurons_equal": real.n == shuffled.n,
        "edges_equal": real.edges == shuffled.edges,
        "in_degree_preserved": real.indptr == shuffled.indptr,
        "out_degree_preserved": outdeg(real) == outdeg(shuffled),
        "weight_multiset_preserved":
            sorted(real.weights) == sorted(shuffled.weights),
        "signed_weight_multiset_preserved":
            sorted(real.weights) == sorted(shuffled.weights),
        "abs_weight_multiset_preserved":
            sorted(map(abs, real.weights))
            == sorted(map(abs, shuffled.weights)),
        "per_post_weight_profile_preserved":
            per_post_weights(real) == per_post_weights(shuffled),
        "sign_counts_preserved":
            Counter(real.signs) == Counter(shuffled.signs),
        "transmitter_counts_preserved":
            Counter(real.transmitters)
            == Counter(shuffled.transmitters),
        "tuple_multiset_preserved":
            Counter(zip(real.indices, real.signs,
                        real.transmitters))
            == Counter(zip(shuffled.indices, shuffled.signs,
                           shuffled.transmitters)),
        "dale_preserved": real_dale == null_dale,
        "mixed_sign_pre_real":
            sum(1 for v in real_dale.values()
                if len({s for s, _ in v}) > 1),
        "mixed_sign_pre_null":
            sum(1 for v in null_dale.values()
                if len({s for s, _ in v}) > 1),
        "class_boundary_counts_preserved":
            class_counts(real) == class_counts(shuffled),
        "topology_preserved": real.indices == shuffled.indices,
        "duplicate_pairs": dup,
        "self_loops": self_loops,
        "real_self_loops": real_self,
    }


# ---------------------------------------------------------------- protocol
def _channel_indices(conn):
    return {ch: [conn.index[i]
                 for i in sensory_from_channels(conn, {ch: 1.0})]
            for ch in ("vision_center", "vision_left",
                       "vision_right", "odor_left", "odor_right",
                       "looming")}


def _motor_indices(conn):
    motor_idx, side_idx = {}, {}
    for neuron in conn.by_role("motor"):
        i = conn.index[neuron.id]
        motor_idx.setdefault(neuron.action or neuron.name
                             or neuron.id, []).append(i)
        side_idx.setdefault(
            f"{neuron.action or neuron.name or neuron.id}:"
            f"{neuron.side or 'unknown'}", []).append(i)
    return motor_idx, side_idx


def _decode_row(pop, side, channels, brain_source):
    pure = decode_calibrated(
        pop, channels, brain_source=brain_source, mode="rate",
        population_by_side=side, pure_connectome=True)
    calib = decode_calibrated(
        pop, channels, brain_source=brain_source, mode="rate",
        population_by_side=side, pure_connectome=False)
    return {
        "turn": pure["components"]["turn"]["connectome"],
        "escape": pure["components"]["escape"]["connectome"],
        "thrust": pure["components"]["thrust"]["connectome"],
        "turn_pure_total": pure["turn"],
        "escape_pure_total": pure["escape"],
        "turn_interface_total": calib["turn"],
        "escape_interface_total": calib["escape"],
    }


def _run_conditions(conn, brain_source, noise_seed=None, peak=1.0):
    """Components per condition (steady mean of last ticks).

    All conditions propagate as columns of one dense matrix through
    the CSR graph (SpMM), sharing the cruise warm-up; identical
    update rule/gains/decoder to the per-condition loop it replaced
    (verified against the old values in tests). ``noise_seed`` adds
    paired modelled trial variation (Gaussian sd 0.01 on the warm
    activation, same vector for every condition) and ``peak``
    scales the non-cruise stimulus channels -- used by
    pure-vs-interface trials; null bench uses neither.
    Numpy/CSR engine when available, stdlib ``simulate`` otherwise.
    """
    try:
        import numpy as np
        from scipy import sparse
    except ImportError:
        return _run_conditions_stdlib(conn, brain_source,
                                      noise_seed=noise_seed,
                                      peak=peak)
    weights = np.asarray(conn.weights, dtype=float)
    weights = np.where(weights >= 0, weights * EXCITATORY_GAIN,
                       weights * RATE_INHIBITORY_GAIN)
    W = sparse.csr_matrix(
        (weights, np.asarray(conn.indices),
         np.asarray(conn.indptr)), shape=(conn.n, conn.n))
    ch_idx = {ch: np.asarray(idx, dtype=int)
              for ch, idx in _channel_indices(conn).items()}
    motor_idx, side_idx = _motor_indices(conn)
    motor_idx = {k: np.asarray(v, dtype=int)
                 for k, v in motor_idx.items()}
    side_idx = {k: np.asarray(v, dtype=int)
                for k, v in side_idx.items()}
    names = list(CONDITIONS)
    scaled = {}
    for name, channels in CONDITIONS.items():
        scaled[name] = {
            ch: (v if ch == "vision_center" else v * peak)
            for ch, v in channels.items()}
    inp = np.zeros((conn.n, len(names)))
    for j, name in enumerate(names):
        for ch, v in scaled[name].items():
            idx = ch_idx.get(ch)
            if idx is not None and len(idx):
                inp[idx, j] = np.maximum(
                    inp[idx, j], max(0.0, min(1.0, float(v))))
    cruise_inp = np.zeros(conn.n)
    idx = ch_idx.get("vision_center")
    if idx is not None and len(idx):
        cruise_inp[idx] = CRUISE["vision_center"]
    warm = np.zeros(conn.n)
    for _ in range(WARMUP_STEPS):
        warm = 0.35 * warm + 0.65 * np.tanh(
            1.6 * (cruise_inp + W @ warm))
    if noise_seed is not None:
        warm = warm + np.random.default_rng(
            int(noise_seed)).normal(0.0, 0.01, conn.n)
    A = np.repeat(warm[:, None], len(names), axis=1)
    rows = {name: [] for name in names}
    for tick in range(TICKS):
        for _ in range(STEPS_PER_TICK):
            A = 0.35 * A + 0.65 * np.tanh(1.6 * (inp + W @ A))
        if tick >= TICKS - MEASURE_LAST_TICKS:
            for j, name in enumerate(names):
                a = A[:, j]
                pop = {k: float(a[v].mean()) if len(v) else 0.0
                       for k, v in motor_idx.items()}
                side = {k: float(a[v].mean()) if len(v) else 0.0
                        for k, v in side_idx.items()}
                rows[name].append(_decode_row(
                    pop, side, scaled[name], brain_source))
    return {name: {k: statistics.fmean(r[k] for r in rows[name])
                   for k in rows[name][0]} for name in names}


def _run_conditions_stdlib(conn, brain_source, noise_seed=None,
                           peak=1.0):
    warm = simulate(conn, sensory_from_channels(conn, CRUISE),
                    steps=WARMUP_STEPS,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=RATE_INHIBITORY_GAIN)
    base = list(warm.final)
    if noise_seed is not None:
        rng = random.Random(int(noise_seed))
        base = [v + rng.gauss(0.0, 0.01) for v in base]
    out = {}
    for name, channels in CONDITIONS.items():
        scaled = {ch: (v if ch == "vision_center" else v * peak)
                  for ch, v in channels.items()}
        act = list(base)
        rows = []
        for tick in range(TICKS):
            sim = simulate(
                conn, sensory_from_channels(conn, scaled),
                steps=STEPS_PER_TICK, initial=act,
                excitatory_gain=EXCITATORY_GAIN,
                inhibitory_gain=RATE_INHIBITORY_GAIN)
            act = list(sim.final)
            if tick >= TICKS - MEASURE_LAST_TICKS:
                rows.append(_decode_row(
                    sim.motor_population_readout(conn),
                    sim.motor_population_by_side(conn),
                    scaled, brain_source))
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
# "topology-carried" requires beating the null distribution.
_DIRECTIONAL = ("odor_lateralisation", "vision_lateralisation",
                "looming_escape_above_cruise")


def empirical_p(real: float, null_values) -> float:
    """One-sided empirical p = (1 + #{null >= real}) / (1 + N)."""
    null_values = list(null_values)
    return ((1 + sum(1 for v in null_values if v >= real))
            / (1 + len(null_values)))


def _summarise(real: float, null_values: list[float]) -> dict:
    mean = statistics.fmean(null_values)
    sd = (statistics.stdev(null_values)
          if len(null_values) > 1 else 0.0)
    z = (real - mean) / sd if sd > 0 else None
    pct = (sum(1 for v in null_values if v <= real)
           / len(null_values)) if null_values else None
    return {
        "real": round(real, 6),
        "null_mean": round(mean, 6),
        "null_sd": round(sd, 6),
        "null_min": round(min(null_values), 6) if null_values else None,
        "null_max": round(max(null_values), 6) if null_values else None,
        "effect_z": round(z, 3) if z is not None else None,
        "effect_size": round(z, 3) if z is not None else None,
        "empirical_p_one_sided": round(
            empirical_p(real, null_values), 6),
        "real_percentile_vs_null":
            round(pct, 3) if pct is not None else None,
        "n_seeds": len(null_values),
        "null_values": [round(v, 6) for v in null_values],
        # Back-compat aliases for existing consumers.
        "shuffled_mean": round(mean, 6),
        "shuffled_sd": round(sd, 6),
        "shuffled_min": round(min(null_values), 6)
        if null_values else None,
        "shuffled_max": round(max(null_values), 6)
        if null_values else None,
        "real_percentile_vs_shuffled":
            round(pct, 3) if pct is not None else None,
    }


def _verdict(metrics: dict, mode: str = DEFAULT_MODE) -> dict:
    """Honest verdict generated from the numbers, per metric."""
    per = {}
    carried, not_carried = [], []
    for name in _DIRECTIONAL:
        m = metrics[name]
        z, p = m["effect_z"], m["empirical_p_one_sided"]
        # p<0.05, or p at its minimum possible value 1/(N+1)
        # (real exceeds every null -- the strongest statement a
        # small-N live run can make; labelled provisional below).
        p_min = 1.0 / (m["n_seeds"] + 1)
        ok = bool(m["real"] > 0 and z is not None and z >= 2.0
                  and (p < 0.05 or p <= p_min + 1e-12))
        per[name] = {
            "topology_carried": ok,
            "empirical_p_one_sided": p,
            "effect_z": z,
            "reading": (
                f"real {m['real']:+.4f} vs null({mode}) "
                f"{m['null_mean']:+.4f}±{m['null_sd']:.4f} "
                f"(z={z:+.2f}, p={p:.4f}, N={m['n_seeds']}"
                + (", small-N provisional: p is the minimum "
                   "possible at this N)" if m["n_seeds"] < 19
                   else ")")
                if z is not None else
                f"real {m['real']:+.4f}; null sd 0"),
        }
        (carried if ok else not_carried).append(name)
    if carried and not_carried:
        headline = (
            f"mixed ({mode}): " + ", ".join(carried)
            + " exceed(s) the null controls; "
            + ", ".join(not_carried) + " do(es) not -- that "
            "steering is not carried by this extract's specific "
            "wiring under this readout and remains "
            "interface-carried in calibrated mode")
    elif carried:
        headline = (f"all directional metrics exceed the {mode} "
                    "null controls in this extract/readout")
    else:
        headline = (f"no directional metric exceeds the {mode} "
                    "null controls; the readout components are "
                    "explained by preserved structure + labels, "
                    "not specific wiring, in this extract")
    return {"headline": headline, "per_metric": per,
            "criterion": "real > 0 (expected direction) and "
                         "effect_z >= 2 and empirical one-sided "
                         "p = (1+#{null>=real})/(1+N) < 0.05 "
                         "(or p at minimum 1/(N+1) for small-N "
                         "live runs, labelled provisional)"}


def _protocol(mode: str) -> dict:
    return {
        "conditions": CONDITIONS,
        "warmup_steps_cruise": WARMUP_STEPS,
        "ticks": TICKS,
        "steps_per_tick": STEPS_PER_TICK,
        "measure_last_ticks_mean": MEASURE_LAST_TICKS,
        "decoder": "decode_calibrated(pure_connectome=True) "
                   "connectome components only; interface "
                   "steering disabled for real AND null",
        "null_mode": mode,
        "null": {
            "sign_preserving_degree":
                "(pre,sign,transmitter) tuples permuted among "
                "same-sign post slots; in/out degree, per-post "
                "E/I in-degree, per-post signed-weight profile, "
                "Dale exact; specific wiring destroyed",
            "class_boundary":
                "tuples permuted within (pre-class->post-class, "
                "sign), class=sensory/interneuron/motor; class-"
                "boundary counts + all degree/Dale invariants "
                "exact; within-class-pair wiring destroyed",
            "weight_only":
                "topology/sign/transmitter fixed; weight "
                "magnitudes permuted within sign class; signed-"
                "weight multiset + Dale exact; per-post weight "
                "sums not preserved",
        }[mode],
        "statistics": "empirical one-sided p=(1+#{null>=real})/"
                      "(1+N); effect_z=(real-null_mean)/null_sd",
    }


def _assemble(conn, brain_source, mode, seeds, real_cond,
              null_metrics_list, invariants) -> dict:
    real_metrics = _metrics(real_cond)
    metrics = {
        name: _summarise(real_metrics[name],
                         [m[name] for m in null_metrics_list])
        for name in real_metrics
    }
    return {
        "kind": "real_vs_null_pure_connectome",
        "null_mode": mode,
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "neurons": conn.n,
        "edges": conn.edges,
        "connectome_hash": connectome_hash(conn),
        "seeds": list(seeds),
        "protocol": _protocol(mode),
        "invariants_first_seed": invariants,
        "real_conditions": {
            k: {kk: round(vv, 6) for kk, vv in v.items()}
            for k, v in real_cond.items()},
        "metrics": metrics,
        "verdict": _verdict(metrics, mode),
        "honesty": "Internal control on a subcircuit extract with "
                   "abstract rate dynamics and labelled readout "
                   "calibration. Beating a null shows the "
                   "destroyed structure matters for that component "
                   "in this system; it is not biological "
                   "validation, and failing to beat it means that "
                   "component must not be described as connectome "
                   "steering.",
    }


def run_shuffle_bench(conn, brain_source="malecns",
                      seeds=DEFAULT_SEEDS, seed_start=0,
                      progress=None, mode=DEFAULT_MODE) -> dict:
    """Real vs ``seeds`` null graphs (one mode) over all conditions."""
    mode = canonical_null_mode(mode)
    seeds = int(seeds)
    if seeds < 2:
        raise ValueError("seeds >= 2 for mean/sd")
    real_cond = _run_conditions(conn, brain_source)
    null_metrics, invariants = [], None
    for s in range(seed_start, seed_start + seeds):
        null = null_graph(conn, seed=s, mode=mode)
        if invariants is None:
            invariants = shuffle_invariants(conn, null)
        null_metrics.append(
            _metrics(_run_conditions(null, brain_source)))
        if progress is not None:
            progress(len(null_metrics), seeds)
    return _assemble(conn, brain_source, mode,
                     range(seed_start, seed_start + seeds),
                     real_cond, null_metrics, invariants)


def run_null_one_seed(conn, brain_source="malecns", seed=0,
                      mode=DEFAULT_MODE) -> dict:
    """Live single-seed null API: real vs one null graph.

    Returns per-metric real/null/delta and exact invariants. One
    seed cannot give a p-value or effect size -- those need the
    precomputed distribution (frontend/public/null-results.json)
    or run_shuffle_bench with many seeds; this endpoint exists so
    a viewer can watch one concrete control graph, labelled as such.
    """
    mode = canonical_null_mode(mode)
    real_metrics = _metrics(_run_conditions(conn, brain_source))
    null = null_graph(conn, seed=seed, mode=mode)
    null_metrics = _metrics(_run_conditions(null, brain_source))
    return {
        "kind": "real_vs_one_null_seed_pure_connectome",
        "null_mode": mode,
        "seed": int(seed),
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "neurons": conn.n,
        "edges": conn.edges,
        "connectome_hash": connectome_hash(conn),
        "protocol": _protocol(mode),
        "invariants": shuffle_invariants(conn, null),
        "metrics": {
            name: {"real": round(real_metrics[name], 6),
                   "null": round(null_metrics[name], 6),
                   "delta_real_minus_null": round(
                       real_metrics[name] - null_metrics[name], 6)}
            for name in real_metrics},
        "note": "Single seed: a concrete control graph, not a "
                "distribution. No p-value/effect size from N=1; "
                "see precomputed null-results.json (N>=200/mode).",
    }


# ------------------------------------------------------- pure vs interface
# Pre-registered before running the seeded trials (2026-12-31):
# sustained stimulus (peak 0.92-1.0), cruise warm-up, paired noise
# sd 0.01, mean decode total over last 10 of 40 ticks. Turn
# threshold 0.05: above cruise |turn| (~0.000) and the 0.004
# deadband by an order of magnitude, 10% of the interface odor
# coefficient; escape threshold 0.30 = the experiment escape
# threshold. Criteria are not tuned per mode: same bar pure and
# interface, failures reported as failures.
PURE_INTERFACE_CRITERIA = {
    "odor_left": {"command": "turn", "op": "<=", "threshold": -0.05,
                  "meaning": "turn toward odor on the left"},
    "odor_right": {"command": "turn", "op": ">=", "threshold": 0.05,
                   "meaning": "turn toward odor on the right"},
    "vision_left": {"command": "turn", "op": ">=", "threshold": 0.05,
                    "meaning": "turn away from vision on the left"},
    "vision_right": {"command": "turn", "op": "<=",
                     "threshold": -0.05,
                     "meaning": "turn away from vision on the right"},
    "looming": {"command": "escape", "op": ">=", "threshold": 0.30,
                "meaning": "escape command clears 0.30"},
}


def _wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def pure_vs_interface_trials(conn, brain_source="malecns",
                             seeds=100, seed_base=20261231,
                             progress=None) -> dict:
    """Seeded success rates: pure-connectome vs interface decoding.

    Paired by seed: identical warm-up noise and stimulus peak, and
    identical activation trajectory (the decoder does not feed back
    into dynamics in this protocol), so any success-rate difference
    is exactly the labelled interface terms. Sustained-stimulus
    protocol, not free-flight behaviour; success criteria are
    PURE_INTERFACE_CRITERIA, fixed before the run.
    """
    seeds = int(seeds)
    if seeds < 1:
        raise ValueError("seeds >= 1")
    tally = {cond: {"pure": [], "interface": []}
             for cond in PURE_INTERFACE_CRITERIA}
    values = {cond: {"pure": [], "interface": []}
              for cond in PURE_INTERFACE_CRITERIA}
    for i in range(seeds):
        seed = int(seed_base) + i
        peak = random.Random(seed).uniform(0.92, 1.0)
        cond = _run_conditions(conn, brain_source,
                               noise_seed=seed, peak=peak)
        for name, crit in PURE_INTERFACE_CRITERIA.items():
            for mode_name in ("pure", "interface"):
                v = cond[name][f"{crit['command']}_{mode_name}_total"]
                values[name][mode_name].append(v)
                ok = (v <= crit["threshold"] if crit["op"] == "<="
                      else v >= crit["threshold"])
                tally[name][mode_name].append(bool(ok))
        if progress is not None:
            progress(i + 1, seeds)
    conditions = {}
    for name, crit in PURE_INTERFACE_CRITERIA.items():
        row = {"criterion": crit}
        for mode_name in ("pure", "interface"):
            k = sum(tally[name][mode_name])
            vals = values[name][mode_name]
            row[mode_name] = {
                "successes": k, "trials": seeds,
                "success_rate": round(k / seeds, 4),
                "wilson_95ci": _wilson(k, seeds),
                "mean_command": round(statistics.fmean(vals), 6),
                "sd_command": round(
                    statistics.stdev(vals) if seeds > 1 else 0.0, 6),
            }
        row["paired"] = {
            "both_succeed": sum(
                1 for a, b in zip(tally[name]["pure"],
                                  tally[name]["interface"])
                if a and b),
            "pure_only": sum(
                1 for a, b in zip(tally[name]["pure"],
                                  tally[name]["interface"])
                if a and not b),
            "interface_only": sum(
                1 for a, b in zip(tally[name]["pure"],
                                  tally[name]["interface"])
                if b and not a),
            "neither": sum(
                1 for a, b in zip(tally[name]["pure"],
                                  tally[name]["interface"])
                if not a and not b),
        }
        conditions[name] = row
    return {
        "kind": "pure_vs_interface_seeded_success_rates",
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "neurons": conn.n, "edges": conn.edges,
        "connectome_hash": connectome_hash(conn),
        "seeds": seeds, "seed_base": int(seed_base),
        "protocol": {
            "conditions": CONDITIONS,
            "warmup_steps_cruise": WARMUP_STEPS,
            "ticks": TICKS, "steps_per_tick": STEPS_PER_TICK,
            "measure_last_ticks_mean": MEASURE_LAST_TICKS,
            "trial_variation_modelled": "Gaussian noise sd 0.01 on "
                "warm activation + stimulus peak uniform "
                "0.92-1.0, paired across pure/interface and "
                "across conditions within a seed",
            "criteria": "PURE_INTERFACE_CRITERIA in "
                        "flybrain/shuffle_bench.py, fixed before "
                        "the run; same thresholds both modes",
            "note": "Sustained-stimulus decode success, not "
                    "free-flight behaviour. Interface mode adds "
                    "the labelled hand-set terms; pure mode "
                    "disables them (readout calibration remains).",
        },
        "conditions": conditions,
    }


def assemble_null_results(conn, brain_source, per_mode_results,
                          pure_interface=None, reproduce_cmd=None,
                          generated=None) -> dict:
    """Bundle per-mode bench results into the shipped JSON shape."""
    return {
        "kind": "null_model_results",
        "brain_source": brain_source,
        "source_label": conn.source_label,
        "neurons": conn.n,
        "edges": conn.edges,
        "connectome_hash": connectome_hash(conn),
        "generated": generated,
        "reproduce_cmd": reproduce_cmd,
        "null_modes": {mode: per_mode_results[mode]
                       for mode in per_mode_results},
        "pure_vs_interface": pure_interface,
        "honesty": "Negative results are included verbatim: a "
                   "metric that does not beat its null is not "
                   "topology-carried in this extract/readout. "
                   "Internal control, not biological validation. "
                   "See docs/null-models.md.",
    }


def run_null_models(conn, brain_source="malecns", seeds=200,
                    seed_start=0, modes=NULL_MODES,
                    pure_interface_seeds=100, progress=None,
                    reproduce_cmd=None, generated=None) -> dict:
    """All null modes + pure/interface trials (sequential).

    tools/null_models.py parallelises the per-seed work across
    processes and assembles the identical shape; this sequential
    version is the reference implementation.
    """
    per_mode = {}
    for mode in modes:
        per_mode[mode] = run_shuffle_bench(
            conn, brain_source=brain_source, seeds=seeds,
            seed_start=seed_start, mode=mode,
            progress=(lambda d, t, m=mode: progress(m, d, t))
            if progress else None)
    pure_interface = None
    if pure_interface_seeds:
        pure_interface = pure_vs_interface_trials(
            conn, brain_source=brain_source,
            seeds=pure_interface_seeds)
    return assemble_null_results(
        conn, brain_source, per_mode, pure_interface,
        reproduce_cmd=reproduce_cmd, generated=generated)


def shuffle_bench_summary(result: dict | None,
                          status: str = "done") -> dict:
    """Compact /health summary (full result via endpoint/CLI)."""
    if result is None:
        return {"status": status, "verdict": None,
                "note": "not run yet; GET /shuffle_bench or WS "
                        "{type: run_shuffle_bench} starts it "
                        "(cached per brain/seeds); precomputed "
                        "N>=200 nulls in null-results.json"}
    return {
        "status": status,
        "brain_source": result["brain_source"],
        "null_mode": result.get("null_mode", DEFAULT_MODE),
        "seeds": len(result["seeds"]),
        "metrics": {
            name: {k: v for k, v in result["metrics"][name].items()
                   if k != "null_values"}
            for name in _DIRECTIONAL},
        "verdict": result["verdict"]["headline"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="flybrain.shuffle_bench",
        description="Real vs null-model connectome benchmark "
                    "(pure-connectome decode)")
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default=None)
    p.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--mode", default=DEFAULT_MODE,
                   help="null mode: " + "|".join(NULL_MODES)
                        + " (aliases rewire/shuffle_weights)")
    p.add_argument("--one-seed", type=int, default=None,
                   metavar="SEED",
                   help="live one-seed API result for this seed")
    p.add_argument("--pure-interface-seeds", type=int, default=0,
                   help="also run pure-vs-interface trials")
    p.add_argument("--json", action="store_true",
                   help="full JSON result (default: summary table)")
    args = p.parse_args(argv)
    from .brains import resolve_brain
    from .connectome import load_connectome
    spec = resolve_brain(args.brain)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    if args.one_seed is not None:
        print(json.dumps(run_null_one_seed(
            conn, brain_source=spec["brain_source"],
            seed=args.one_seed, mode=args.mode), indent=2))
        return 0
    result = run_shuffle_bench(
        conn, brain_source=spec["brain_source"], seeds=args.seeds,
        seed_start=args.seed_start, mode=args.mode,
        progress=lambda d, t: print(f"seed {d}/{t}", flush=True)
        if not args.json else None)
    if args.pure_interface_seeds:
        result = {"null_bench": result,
                  "pure_vs_interface": pure_vs_interface_trials(
                      conn, brain_source=spec["brain_source"],
                      seeds=args.pure_interface_seeds)}
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    bench = result.get("null_bench", result)
    print(f"{spec['source_label']}: {conn.n} neurons, "
          f"{conn.edges} edges, {args.seeds} null seeds "
          f"({bench['null_mode']})")
    print(f"invariants (seed {args.seed_start}): "
          f"{bench['invariants_first_seed']}")
    for name, m in bench["metrics"].items():
        print(f"{name:32s} real {m['real']:+.4f}  null "
              f"{m['null_mean']:+.4f}±{m['null_sd']:.4f}  "
              f"z={m['effect_z']}  p={m['empirical_p_one_sided']}")
    print("verdict:", bench["verdict"]["headline"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
