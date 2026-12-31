"""Baseline traces, top pathways, and null-model (shuffle) controls.

Purpose: tell whether a motor readout comes from connectome topology or
just from degree/weight/label structure. Three null modes, all seeded:

- ``sign_preserving_degree``: the whole ``(pre, sign, transmitter)``
  tuple is permuted across postsynaptic edge slots *of the same
  sign*. The signed weight stays with the post slot, so per-post
  incoming signed-weight profile, in-degree, out-degree, per-post
  excitatory/inhibitory in-degree, sign counts, transmitter counts
  and the signed-weight multiset are all exact, and Dale consistency
  is preserved exactly: a presynaptic neuron emits the same
  sign/transmitter on every outgoing edge in the null as in the
  real graph (the multiset of (pre, sign, transmitter) tuples is
  unchanged, and a tuple only lands on a slot whose weight already
  carries its sign, so sign and signed weight can never disagree).
  What is destroyed: which neurons connect to which. Restricting
  swaps to same-sign slots makes this a *stricter* (harder to beat)
  null than unrestricted tuple permutation: per-neuron E/I balance
  cannot explain a real-vs-null difference either. (Pre-2026-12-31
  the shuffle permuted ``pre`` alone and left sign with the post
  slot, which broke Dale: an excitatory neuron could emit
  inhibitory edges in the control. That was the critique this
  fixes.)
- ``class_boundary``: as above, but tuples are permuted only among
  slots sharing the same (pre-class -> post-class, sign), class =
  sensory/interneuron/motor role. Additionally preserves every
  pre-class->post-class edge count (per sign) exactly, so
  sensory->inter, inter->motor etc. wiring *counts* cannot explain
  a difference; only within-class-pair specific wiring is
  destroyed.
- ``weight_only``: topology, sign and transmitter fixed; weight
  magnitudes are permuted *within sign class* (excitatory magnitudes
  among excitatory edges, inhibitory among inhibitory), so
  ``w = sign * permuted|w|`` keeps Dale and the signed-weight
  multiset exact. Per-post incoming |weight| sums are NOT preserved
  (post-normalisation is broken by design -- that is what this null
  tests: does the specific weight assignment matter?).

Legacy aliases: ``rewire`` -> ``sign_preserving_degree``,
``shuffle_weights`` -> ``weight_only`` (semantics corrected as above;
old results under those names are not comparable).

Self-loops / duplicate (post, pre) pairs created by permutation are
repaired by swapping whole tuples between slots (within the same
class-boundary group in that mode), preserving every invariant above.
On a dense tiny graph repair may fail within the attempt bound;
leftover duplicates/self-loops are then counted honestly by
``shuffle_bench.shuffle_invariants`` instead of looping forever.

These are internal controls on an extract + abstract dynamics, not
biological validation. See docs/null-models.md.
"""
from __future__ import annotations
import random, statistics
from .connectome import Connectome, simulate, sensory_from_modalities

NULL_MODES = ("sign_preserving_degree", "class_boundary", "weight_only")
_MODE_ALIASES = {"rewire": "sign_preserving_degree",
                 "shuffle_weights": "weight_only",
                 "degree": "sign_preserving_degree",
                 "class": "class_boundary",
                 "weights": "weight_only"}


def canonical_null_mode(mode) -> str:
    mode = _MODE_ALIASES.get(str(mode), str(mode))
    if mode not in NULL_MODES:
        raise ValueError(
            f"mode must be one of {NULL_MODES} (aliases "
            f"{sorted(_MODE_ALIASES)}), got {mode!r}")
    return mode


def _clone(conn, indices, weights, signs=None, transmitters=None,
           label_suffix=" [ablation control]"):
    return Connectome(list(conn.neurons), list(conn.indptr), list(indices),
                      list(weights), conn.source_label + label_suffix,
                      dict(conn.load_report),
                      signs=list(signs if signs is not None else conn.signs),
                      transmitters=list(transmitters if transmitters is not None
                                        else conn.transmitters))


def _post_array(conn):
    post = []
    for p in range(conn.n):
        post.extend([p] * (conn.indptr[p + 1] - conn.indptr[p]))
    return post


def _repair(post, pre, groups, rng, bad=None, seen=None,
            donors_by_group=None, n_neurons=None):
    """Swap pre endpoints between slots to remove self-loops/dup pairs.

    ``groups``: slot -> group key (or None = one group); swaps only
    within a group, so group-level invariants survive repair.
    Returns ``(perm2, cur_pre)`` where slot i ends holding the tuple
    that started repair at slot ``perm2[i]``; the caller composes
    this with its initial permutation so sign/transmitter travel
    with pre. ``bad``/``seen``/``donors_by_group`` may be precomputed
    vectorised by the numpy path (seen = set of post*n+pre codes of
    good slots). Leftover bad slots after bounded multi-pass repair
    are counted honestly by shuffle_invariants, never hidden.
    """
    n = n_neurons or ((max(post) + 1) if post else 0)
    perm = list(range(len(pre)))
    cur_pre = list(pre)
    if seen is None:
        seen = set()
        bad = []
        for i in range(len(pre)):
            code = post[i] * n + cur_pre[i]
            if post[i] == cur_pre[i] or code in seen:
                bad.append(i)
            else:
                seen.add(code)
    if donors_by_group is None and groups is not None:
        donors_by_group = {}
        for i, g in enumerate(groups):
            donors_by_group.setdefault(g, []).append(i)
    good = [True] * len(pre)
    for i in bad:
        good[i] = False
    remaining = list(bad)
    for attempt_bound in (300, 2000, 2000):
        if not remaining:
            break
        still = []
        for i in remaining:
            if good[i]:
                continue  # fixed as another slot's donor
            donors = (None if groups is None
                      else donors_by_group[groups[i]])
            fixed = False
            for _attempt in range(attempt_bound):
                j = (rng.randrange(len(pre)) if donors is None
                     else donors[rng.randrange(len(donors))])
                if j == i or post[j] == post[i] \
                        or cur_pre[j] == cur_pre[i]:
                    continue
                if post[i] == cur_pre[j] or post[j] == cur_pre[i]:
                    continue
                new_i = post[i] * n + cur_pre[j]
                new_j = post[j] * n + cur_pre[i]
                if new_i in seen or new_j in seen or new_i == new_j:
                    continue
                # Only good slots' codes are in `seen`; discarding
                # a bad donor's code would evict the good first
                # occurrence of that pair and allow a duplicate.
                if good[i]:
                    seen.discard(post[i] * n + cur_pre[i])
                if good[j]:
                    seen.discard(post[j] * n + cur_pre[j])
                seen.add(new_i); seen.add(new_j)
                good[i] = good[j] = True
                cur_pre[i], cur_pre[j] = cur_pre[j], cur_pre[i]
                perm[i], perm[j] = perm[j], perm[i]
                fixed = True
                break
            if not fixed:
                still.append(i)
        remaining = still
    return perm, cur_pre


def _null_graph_stdlib(conn, seed, mode):
    rng = random.Random(seed)
    post = _post_array(conn)
    if mode == "weight_only":
        weights = list(conn.weights)
        for sign in (1, -1):
            slots = [k for k, s in enumerate(conn.signs) if s == sign]
            mags = [abs(conn.weights[k]) for k in slots]
            rng.shuffle(mags)
            for k, m in zip(slots, mags):
                weights[k] = sign * m
        return _clone(conn, conn.indices, weights,
                      label_suffix=f" [null shuffle:{mode} seed={seed}]")
    roles = [n.role for n in conn.neurons]
    if mode == "class_boundary":
        groups = [(roles[conn.indices[k]], roles[post[k]],
                   conn.signs[k]) for k in range(conn.edges)]
    else:
        groups = list(conn.signs)
    # Permute source slots within each group.
    perm = list(range(conn.edges))
    by_group = {}
    for k, g in enumerate(groups):
        by_group.setdefault(g, []).append(k)
    for slots in by_group.values():
        src = list(slots)
        rng.shuffle(src)
        for slot, source in zip(slots, src):
            perm[slot] = source
    pre = [conn.indices[perm[k]] for k in range(conn.edges)]
    # Repair needs groups keyed by slot; donor swaps stay in-group.
    # _repair works on (post, cur_pre) and returns updated perm.
    perm2, pre = _repair(post, pre, groups, rng)
    perm = [perm[perm2[k]] for k in range(conn.edges)]
    signs = [conn.signs[perm[k]] for k in range(conn.edges)]
    nts = [conn.transmitters[perm[k]] for k in range(conn.edges)]
    # Same-sign slots only: signed weight stays with the post slot
    # and already carries the tuple's sign.
    weights = list(conn.weights)
    return _clone(conn, pre, weights, signs, nts,
                  label_suffix=f" [null shuffle:{mode} seed={seed}]")


def _null_graph_numpy(conn, seed, mode):
    import numpy as np
    rng = np.random.default_rng(int(seed))
    post = np.repeat(np.arange(conn.n),
                     np.diff(np.asarray(conn.indptr, dtype=np.int64)))
    signs0 = np.asarray(conn.signs, dtype=np.int64)
    if mode == "weight_only":
        weights = np.asarray(conn.weights, dtype=float).copy()
        for sign in (1, -1):
            slots = np.flatnonzero(signs0 == sign)
            mags = np.abs(weights[slots])
            weights[slots] = sign * mags[rng.permutation(len(slots))]
        return _clone(conn, list(conn.indices), weights.tolist(),
                      label_suffix=f" [null shuffle:{mode} seed={seed}]")
    indices0 = np.asarray(conn.indices, dtype=np.int64)
    if mode == "class_boundary":
        role_id = {"sensory": 0, "interneuron": 1, "motor": 2}
        roles = np.array([role_id.get(n.role, 1)
                          for n in conn.neurons], dtype=np.int64)
        groups_arr = (roles[indices0] * 3 + roles[post]) * 2 \
            + (signs0 > 0)
    else:
        groups_arr = (signs0 > 0).astype(np.int64)
    groups = groups_arr.tolist()
    order = np.argsort(groups_arr, kind="stable")
    _uniq, starts = np.unique(groups_arr[order], return_index=True)
    bounds = list(starts) + [conn.edges]
    perm = np.arange(conn.edges)
    donors_by_group = {}
    for gi, g in enumerate(_uniq.tolist()):
        slots = order[bounds[gi]:bounds[gi + 1]]
        perm[slots] = slots[rng.permutation(len(slots))]
        donors_by_group[g] = slots.tolist()
    pre_arr = indices0[perm]
    # Vectorised bad-slot detection; repair touches bad slots only.
    code = post * np.int64(conn.n) + pre_arr
    _uniq, first_idx = np.unique(code, return_index=True)
    good = np.zeros(conn.edges, dtype=bool)
    good[first_idx] = True
    good &= post != pre_arr
    bad = np.flatnonzero(~good).tolist()
    seen = set(code[good].tolist())
    perm2, pre = _repair(post.tolist(), pre_arr.tolist(), groups,
                         random.Random(int(seed) ^ 0x5EED),
                         bad=bad, seen=seen,
                         donors_by_group=donors_by_group,
                         n_neurons=conn.n)
    perm = perm[np.asarray(perm2, dtype=np.int64)]
    signs = signs0[perm]
    nts_src = conn.transmitters
    nts = [nts_src[int(k)] for k in perm]
    # Same-sign slots only: signed weights stay with post slots.
    return _clone(conn, pre, list(conn.weights), signs.tolist(), nts,
                  label_suffix=f" [null shuffle:{mode} seed={seed}]")


def null_graph(conn: Connectome, seed=0,
               mode="sign_preserving_degree") -> Connectome:
    """Seeded null-model control graph (see module docstring).

    The returned graph shares the neuron list; its ``load_report``
    is copied and stamped ``null_model`` so it can never be mistaken
    for the real extract downstream.
    """
    mode = canonical_null_mode(mode)
    try:
        out = _null_graph_numpy(conn, seed, mode)
    except ImportError:
        out = _null_graph_stdlib(conn, seed, mode)
    report = dict(conn.load_report)
    report["null_model"] = {
        "seed": int(seed), "mode": mode,
        "kind": "dale_preserving_null" if mode != "weight_only"
                else "weight_magnitude_permutation_within_sign",
        "note": ("(pre,sign,transmitter) tuple permuted among "
                 "same-sign slots; signed weight stays with post "
                 "slot; Dale + per-post E/I in-degree preserved"
                 if mode != "weight_only" else
                 "topology/sign/transmitter fixed; |weight| "
                 "permuted within sign class; Dale preserved"),
    }
    # Back-compat stamp for older consumers of shuffle controls.
    report["shuffle_control"] = report["null_model"]
    out.load_report = report
    return out


def shuffled_graph(conn: Connectome, seed=0, mode="rewire") -> Connectome:
    """Seeded control graph. Legacy entry point; ``mode`` accepts the
    null modes plus aliases ``rewire`` (= sign_preserving_degree) and
    ``shuffle_weights`` (= weight_only). Semantics were corrected
    2026-12-31 to preserve Dale consistency (see module docstring)."""
    return null_graph(conn, seed=seed, mode=mode)


def top_pathways(conn: Connectome, sim, top_k=10):
    """Strongest contributing edges at the final step (w * a_pre), plus a
    greedy strongest-predecessor chain back from the top motor neuron.
    Caveat (stated in output): strongest-edge tracing over-emphasises a few
    connections and ignores distributed weak pathways."""
    final = sim.final
    # Vectorised top-k: the pure-Python edge scan was ~60 ms/tick
    # locally (389 ms on Render) on the 327k-edge MaleCNS extract and
    # starved the 18 Hz loop (pose-age spikes in live test). Numpy
    # argpartition over w*a_pre is ~1 ms; heap fallback for stdlib.
    heap = None
    try:
        import numpy as np
        cache = getattr(conn, "_edge_arrays", None)
        if cache is None:
            post_arr = np.repeat(
                np.arange(conn.n),
                np.diff(np.asarray(conn.indptr, dtype=np.int64)))
            cache = (np.asarray(conn.weights, dtype=float),
                     np.asarray(conn.indices, dtype=np.int64), post_arr)
            conn._edge_arrays = cache
        weights, indices, post_arr = cache
        contrib = weights * np.asarray(final, dtype=float)[indices]
        k = min(top_k, len(contrib))
        if k:
            part = np.argpartition(-np.abs(contrib), k - 1)[:k]
            heap = [(float(abs(contrib[i])), int(i), int(post_arr[i]))
                    for i in part]
        else:
            heap = []
    except ImportError:
        import heapq
        heap = []
        for post in range(conn.n):
            for k in range(conn.indptr[post], conn.indptr[post + 1]):
                c = abs(conn.weights[k] * final[conn.indices[k]])
                if len(heap) < top_k:
                    heapq.heappush(heap, (c, k, post))
                elif top_k and c > heap[0][0]:
                    heapq.heapreplace(heap, (c, k, post))
    contribs = [{
        "pre": conn.neurons[conn.indices[k]].id,
        "post": conn.neurons[post].id,
        "weight": conn.weights[k], "sign": conn.signs[k],
        "transmitter": conn.transmitters[k],
        "pre_activation": final[conn.indices[k]],
        "contribution": conn.weights[k] * final[conn.indices[k]],
    } for _c, k, post in sorted(heap, reverse=True)]
    motors = conn.by_role("motor")
    chain = []
    if motors:
        cur = max(motors, key=lambda n: final[conn.index[n.id]])
        seen = set()
        while cur is not None and conn.index[cur.id] not in seen:
            seen.add(conn.index[cur.id])
            chain.append({"id": cur.id, "role": cur.role,
                          "activation": final[conn.index[cur.id]]})
            if cur.role == "sensory":
                break
            i = conn.index[cur.id]
            best, best_val = None, 0.0
            for k in range(conn.indptr[i], conn.indptr[i + 1]):
                val = abs(conn.weights[k] * final[conn.indices[k]])
                if val > best_val:
                    best_val, best = val, conn.neurons[conn.indices[k]]
            cur = best
        chain.reverse()
    return {"top_edges": contribs, "top_motor_chain": chain,
            "caveat": "strongest-edge tracing ignores distributed weak pathways"}


def run_ablation(conn: Connectome, modalities: dict, seeds=(0, 1, 2),
                 mode="rewire", steps=12, **sim_kw) -> dict:
    """Baseline vs seeded null controls for one sensory pattern.

    ``mode`` is any null mode (aliases rewire/shuffle_weights
    accepted, Dale-preserving semantics since 2026-12-31)."""
    sensory = sensory_from_modalities(conn, modalities)
    base_sim = simulate(conn, sensory, steps=steps, **sim_kw)
    base_motor = base_sim.motor_readout(conn)
    controls = []
    for seed in seeds:
        ctrl = shuffled_graph(conn, seed=seed, mode=mode)
        motor = simulate(ctrl, sensory, steps=steps, **sim_kw).motor_readout(ctrl)
        controls.append({"seed": seed, "motor": motor,
                         "top": next(iter(motor), None)})
    actions = sorted(set(base_motor) | {a for c in controls for a in c["motor"]})
    summary = {}
    for a in actions:
        vals = [c["motor"].get(a, 0.0) for c in controls]
        summary[a] = {
            "baseline": base_motor.get(a, 0.0),
            "control_mean": statistics.fmean(vals) if vals else 0.0,
            "control_stdev": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "delta_vs_control_mean": base_motor.get(a, 0.0)
                - (statistics.fmean(vals) if vals else 0.0),
        }
    base_top = next(iter(base_motor), None)
    return {
        "mode": mode, "seeds": list(seeds), "modalities": modalities,
        "baseline_motor": base_motor, "baseline_top": base_top,
        "controls": controls, "summary": summary,
        "top_action_survives_controls": bool(controls) and all(
            c["top"] == base_top for c in controls),
        "diagnostics": base_sim.diagnostics,
        "pathways": top_pathways(conn, base_sim),
        "note": "If the top action also wins on shuffled controls, the "
                "readout is driven by the sensory prompt/degree structure, "
                "not by specific connectome topology.",
    }
