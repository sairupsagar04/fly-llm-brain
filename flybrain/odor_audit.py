"""Odor lateralisation deep dive (pre-registered 2027-01-02).

Protocol, candidate pools, metric, train/held-out split and the
adoption gate are fixed in docs/odor-lateralisation-audit.md,
written before the sweep was run. This module implements exactly
that protocol: annotation-defined olfactory pools (ORN control,
ALPN, ALLN, LH, MBON, DNa01/02, shipped composite control), score
= right-mean - left-mean cruise-baseline-subtracted, positive =
turn right, no sign flipping, no gain tuning (sign correctness is
scale-free). Selection on train seeds only; held-out seeds and a
Dale-preserving null decide adoption. A failed gate leaves the
decoder unchanged and odor steering labelled interface-carried.

Dynamics match shuffle_bench: 32-step cruise warm-up, 40 ticks x
4 rate steps, mean of last 10 ticks, inhibitory gain 0.6.
Trial variation is modelled and paired across conditions
(Gaussian sd 0.01 on warm activation, odor peak U[0.7, 1.0]).
"""
from __future__ import annotations

import random
import statistics

from .ablations import null_graph
from .connectome import sensory_from_channels, simulate
from .decoder import EXCITATORY_GAIN, RATE_INHIBITORY_GAIN, decode_calibrated
from .shuffle_bench import empirical_p

CRUISE = {"vision_center": 0.255}
WARMUP_STEPS = 32
TICKS = 40
STEPS_PER_TICK = 4
MEASURE_LAST_TICKS = 10
TRAIN_SEEDS = tuple(range(50))
HELDOUT_SEEDS = tuple(range(1000, 1100))
NULL_SEEDS = tuple(range(2000, 2100))
ADOPTION_MIN_HELDOUT_RATE = 0.80  # strictly greater than, per protocol
ADOPTION_MAX_NULL_P = 0.05

# Fixed candidate list (protocol order). `orn` is the input
# control and is never adoptable.
CANDIDATES = ("orn", "alpn", "alln", "alpn_alln", "lh", "mbon",
              "lh_mbon", "dna01", "dna02", "composite")


def pool_indices(conn) -> dict:
    """{candidate: {"left": [idx], "right": [idx]}} from annotations.

    Pools are annotation-defined only (modality / cell_class /
    name prefix / exact type name). A pool with an empty side
    scores None downstream -- never invented.
    """
    def pick(pred):
        left, right = [], []
        for i, n in enumerate(conn.neurons):
            if not pred(n):
                continue
            if n.side == "left":
                left.append(i)
            elif n.side == "right":
                right.append(i)
        return {"left": left, "right": right}

    pools = {
        "orn": pick(lambda n: n.modality in ("odor_left", "odor_right")),
        "alpn": pick(lambda n: n.cell_class == "ALPN"),
        "alln": pick(lambda n: n.cell_class == "ALLN"),
        "lh": pick(lambda n: n.name.startswith("LH")),
        "mbon": pick(lambda n: n.cell_class == "MBON"),
        "dna01": pick(lambda n: n.name == "DNa01"),
        "dna02": pick(lambda n: n.name == "DNa02"),
    }
    pools["alpn_alln"] = {
        s: pools["alpn"][s] + pools["alln"][s] for s in ("left", "right")}
    pools["lh_mbon"] = {
        s: pools["lh"][s] + pools["mbon"][s] for s in ("left", "right")}
    pools["composite"] = {"left": [], "right": []}  # decoder readout
    return {k: pools[k] for k in CANDIDATES}


def pool_counts(conn) -> dict:
    return {k: {"left": len(v["left"]), "right": len(v["right"])}
            for k, v in pool_indices(conn).items()}


def _scores_from_means(means: dict) -> dict:
    """means: {condition: {candidate: (left_mean, right_mean)}} plus
    means[condition]['composite'] = turn_connectome. Returns
    {candidate: {odor_left, odor_right, lateralisation, paired}}.
    Scores are cruise-baseline-subtracted R-L differences."""
    out = {}
    for cand in CANDIDATES:
        if cand == "composite":
            base = means["cruise"]["composite"]
            left = means["odor_left"]["composite"] - base
            right = means["odor_right"]["composite"] - base
        else:
            def diff(cond):
                lm, rm = means[cond][cand]
                if lm is None or rm is None:
                    return None
                return rm - lm
            base, dl, dr = diff("cruise"), diff("odor_left"), diff("odor_right")
            if base is None or dl is None or dr is None:
                out[cand] = {"odor_left": None, "odor_right": None,
                             "lateralisation": None, "paired": None}
                continue
            left, right = dl - base, dr - base
        out[cand] = {
            "odor_left": left, "odor_right": right,
            "lateralisation": (right - left) / 2.0,
            "paired": bool(right > 0 and left < 0),
        }
    return out


def _trial_means_numpy(conn, pools, noise_seed, peak):
    import numpy as np
    from scipy import sparse

    weights = np.asarray(conn.weights, dtype=float)
    weights = np.where(weights >= 0, weights * EXCITATORY_GAIN,
                       weights * RATE_INHIBITORY_GAIN)
    W = sparse.csr_matrix(
        (weights, np.asarray(conn.indices), np.asarray(conn.indptr)),
        shape=(conn.n, conn.n))
    conds = {
        "cruise": dict(CRUISE),
        "odor_left": {**CRUISE, "odor_left": peak},
        "odor_right": {**CRUISE, "odor_right": peak},
    }
    names = list(conds)
    inp = np.zeros((conn.n, len(names)))
    for j, name in enumerate(names):
        for nid, v in sensory_from_channels(conn, conds[name]).items():
            inp[conn.index[nid], j] = max(inp[conn.index[nid], j], v)
    warm = np.zeros(conn.n)
    cruise_inp = inp[:, 0]
    for _ in range(WARMUP_STEPS):
        warm = 0.35 * warm + 0.65 * np.tanh(1.6 * (cruise_inp + W @ warm))
    if noise_seed is not None:
        warm = warm + np.random.default_rng(int(noise_seed)).normal(
            0.0, 0.01, conn.n)
    A = np.repeat(warm[:, None], len(names), axis=1)
    motor_idx, side_idx = {}, {}
    for neuron in conn.by_role("motor"):
        i = conn.index[neuron.id]
        motor_idx.setdefault(neuron.action or neuron.name or neuron.id,
                             []).append(i)
        side_idx.setdefault(
            f"{neuron.action or neuron.name or neuron.id}:"
            f"{neuron.side or 'unknown'}", []).append(i)
    accum = {name: {c: [0.0, 0.0] for c in CANDIDATES if c != "composite"}
             for name in names}
    composite = {name: [] for name in names}
    measured = 0
    for tick in range(TICKS):
        for _ in range(STEPS_PER_TICK):
            A = 0.35 * A + 0.65 * np.tanh(1.6 * (inp + W @ A))
        if tick < TICKS - MEASURE_LAST_TICKS:
            continue
        measured += 1
        for j, name in enumerate(names):
            a = A[:, j]
            for cand, sides in pools.items():
                if cand == "composite":
                    continue
                for k, side in enumerate(("left", "right")):
                    idx = sides[side]
                    accum[name][cand][k] += (
                        float(a[idx].mean()) if idx else float("nan"))
            pop = {k: float(a[v].mean()) if v else 0.0
                   for k, v in motor_idx.items()}
            side = {k: float(a[v].mean()) if v else 0.0
                    for k, v in side_idx.items()}
            pure = decode_calibrated(
                pop, conds[name], brain_source="malecns", mode="rate",
                population_by_side=side, pure_connectome=True)
            composite[name].append(
                pure["components"]["turn"]["connectome"])
    means = {}
    for name in names:
        means[name] = {}
        for cand in CANDIDATES:
            if cand == "composite":
                means[name][cand] = statistics.fmean(composite[name])
            else:
                lm, rm = accum[name][cand]
                means[name][cand] = (
                    None if lm != lm else lm / measured,
                    None if rm != rm else rm / measured)
    return means


def _trial_means_stdlib(conn, pools, noise_seed, peak):
    warm = simulate(conn, sensory_from_channels(conn, CRUISE),
                    steps=WARMUP_STEPS,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=RATE_INHIBITORY_GAIN)
    base = list(warm.final)
    if noise_seed is not None:
        rng = random.Random(int(noise_seed))
        base = [v + rng.gauss(0.0, 0.01) for v in base]
    conds = {
        "cruise": dict(CRUISE),
        "odor_left": {**CRUISE, "odor_left": peak},
        "odor_right": {**CRUISE, "odor_right": peak},
    }
    means = {}
    for name, channels in conds.items():
        act = list(base)
        accum = {c: [0.0, 0.0] for c in CANDIDATES if c != "composite"}
        composite, measured = [], 0
        for tick in range(TICKS):
            sim = simulate(conn, sensory_from_channels(conn, channels),
                           steps=STEPS_PER_TICK, initial=act,
                           excitatory_gain=EXCITATORY_GAIN,
                           inhibitory_gain=RATE_INHIBITORY_GAIN)
            act = list(sim.final)
            if tick < TICKS - MEASURE_LAST_TICKS:
                continue
            measured += 1
            for cand, sides in pools.items():
                if cand == "composite":
                    continue
                for k, side in enumerate(("left", "right")):
                    idx = sides[side]
                    accum[cand][k] += (
                        statistics.fmean(act[i] for i in idx)
                        if idx else float("nan"))
            pure = decode_calibrated(
                sim.motor_population_readout(conn), channels,
                brain_source="malecns", mode="rate",
                population_by_side=sim.motor_population_by_side(conn),
                pure_connectome=True)
            composite.append(pure["components"]["turn"]["connectome"])
        means[name] = {}
        for cand in CANDIDATES:
            if cand == "composite":
                means[name][cand] = statistics.fmean(composite)
            else:
                lm, rm = accum[cand]
                means[name][cand] = (
                    None if lm != lm else lm / measured,
                    None if rm != rm else rm / measured)
    return means


def trial_scores(conn, pools=None, noise_seed=None, peak=1.0) -> dict:
    """One paired trial -> per-candidate scores (see protocol)."""
    pools = pools if pools is not None else pool_indices(conn)
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        means = _trial_means_numpy(conn, pools, noise_seed, peak)
    except ImportError:
        means = _trial_means_stdlib(conn, pools, noise_seed, peak)
    return _scores_from_means(means)


def _summarise_trials(rows: list[dict]) -> dict:
    out = {}
    for cand in CANDIDATES:
        vals = [r[cand] for r in rows if r[cand]["paired"] is not None]
        if not vals:
            out[cand] = {"n": 0, "paired_rate": None,
                         "mean_lateralisation": None,
                         "mean_odor_left": None, "mean_odor_right": None}
            continue
        out[cand] = {
            "n": len(vals),
            "paired_rate": sum(1 for v in vals if v["paired"]) / len(vals),
            "mean_lateralisation": statistics.fmean(
                v["lateralisation"] for v in vals),
            "mean_odor_left": statistics.fmean(
                v["odor_left"] for v in vals),
            "mean_odor_right": statistics.fmean(
                v["odor_right"] for v in vals),
        }
    return out


def _seeded_rows(conn, pools, seeds):
    rows = []
    for seed in seeds:
        peak = random.Random(int(seed)).uniform(0.7, 1.0)
        rows.append(trial_scores(conn, pools, noise_seed=seed, peak=peak))
    return rows


def select_candidate(train_summary: dict) -> str | None:
    """Train-only selection: highest paired rate, tie-break larger
    mean lateralisation. ORN control excluded."""
    best, best_key = None, None
    for cand in CANDIDATES:
        if cand == "orn":
            continue
        s = train_summary[cand]
        if s["paired_rate"] is None:
            continue
        key = (s["paired_rate"], s["mean_lateralisation"])
        if best_key is None or key > best_key:
            best, best_key = cand, key
    return best


def run_odor_audit(conn, train_seeds=TRAIN_SEEDS,
                   heldout_seeds=HELDOUT_SEEDS,
                   null_seeds=NULL_SEEDS) -> dict:
    """Full pre-registered audit. Returns JSON-serialisable dict."""
    pools = pool_indices(conn)
    train = _summarise_trials(_seeded_rows(conn, pools, train_seeds))
    selected = select_candidate(train)
    heldout = _summarise_trials(_seeded_rows(conn, pools, heldout_seeds))

    # Deterministic real lateralisation for the null comparison.
    real_det = trial_scores(conn, pools, noise_seed=None, peak=1.0)
    null_result = None
    if selected is not None and null_seeds:
        null_vals = []
        for seed in null_seeds:
            shuffled = null_graph(conn, seed=int(seed),
                                  mode="sign_preserving_degree")
            scores = trial_scores(shuffled, pools, noise_seed=None,
                                  peak=1.0)
            val = scores[selected]["lateralisation"]
            if val is not None:
                null_vals.append(val)
        real_val = real_det[selected]["lateralisation"]
        if null_vals and real_val is not None:
            sd = (statistics.pstdev(null_vals)
                  if len(null_vals) > 1 else 0.0)
            null_result = {
                "mode": "sign_preserving_degree",
                "n": len(null_vals),
                "real_lateralisation": real_val,
                "null_mean": statistics.fmean(null_vals),
                "null_sd": sd,
                "z": ((real_val - statistics.fmean(null_vals)) / sd
                      if sd > 0 else None),
                "p_empirical_one_sided": empirical_p(real_val, null_vals),
            }

    held_rate = (heldout[selected]["paired_rate"]
                 if selected else None)
    gate = {
        "selected": selected,
        "heldout_paired_rate": held_rate,
        "heldout_pass": bool(held_rate is not None
                             and held_rate > ADOPTION_MIN_HELDOUT_RATE),
        "null_p": (null_result or {}).get("p_empirical_one_sided"),
        "null_pass": bool(null_result
                          and null_result["p_empirical_one_sided"]
                          < ADOPTION_MAX_NULL_P),
        "not_orn_control": selected not in (None, "orn"),
    }
    gate["adopt"] = bool(gate["heldout_pass"] and gate["null_pass"]
                         and gate["not_orn_control"])
    return {
        "protocol": "docs/odor-lateralisation-audit.md "
                    "(pre-registered 2027-01-02)",
        "pool_counts": pool_counts(conn),
        "train_seeds": [min(train_seeds), max(train_seeds)]
                       if train_seeds else [],
        "heldout_seeds": [min(heldout_seeds), max(heldout_seeds)]
                         if heldout_seeds else [],
        "train": train,
        "heldout": heldout,
        "deterministic_peak1": {
            c: real_det[c] for c in CANDIDATES},
        "null": null_result,
        "gate": gate,
        "verdict": (
            f"ADOPT candidate {selected}" if gate["adopt"] else
            "DO NOT ADOPT: gate failed; decoder unchanged, odor "
            "steering remains labelled interface-carried"),
    }
