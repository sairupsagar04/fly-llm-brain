"""Baseline traces, top pathways, and shuffled-graph ablation controls.

Purpose: tell whether a motor readout comes from connectome topology or
just from the sensory prompt. Controls preserve as much as possible:
- ``shuffle_weights``: same topology, weights permuted among edges.
- ``rewire``: degree-preserving edge swaps (in/out degree of every neuron
  unchanged, signs travel with the swapped target edge weight), so only
  *which* neurons connect to which is destroyed.
All randomness is seeded (random.Random(seed)) for reproducibility.
These are internal controls, not biological validation.
"""
from __future__ import annotations
import copy, random, statistics
from .connectome import Connectome, simulate, sensory_from_modalities


def _clone(conn, indices, weights, signs=None, transmitters=None):
    return Connectome(list(conn.neurons), list(conn.indptr), list(indices),
                      list(weights), conn.source_label + " [ablation control]",
                      dict(conn.load_report),
                      signs=list(signs if signs is not None else conn.signs),
                      transmitters=list(transmitters if transmitters is not None
                                        else conn.transmitters))


def shuffled_graph(conn: Connectome, seed=0, mode="rewire") -> Connectome:
    """Seeded control graph. mode: 'rewire' (degree-preserving) or
    'shuffle_weights' (topology kept, weights permuted)."""
    rng = random.Random(seed)
    if mode == "shuffle_weights":
        pairs = list(zip(conn.weights, conn.signs, conn.transmitters))
        rng.shuffle(pairs)
        return _clone(conn, conn.indices, [p[0] for p in pairs],
                      [p[1] for p in pairs], [p[2] for p in pairs])
    if mode != "rewire":
        raise ValueError(f"mode must be rewire|shuffle_weights, got {mode!r}")
    # Edge list (post, pre, weight, sign, nt); swap pre endpoints between
    # two edges with different posts/pres. In-degree per post and out-degree
    # per pre are preserved exactly; duplicate/self edges created by a swap
    # are rejected and retried a bounded number of times.
    edges = []
    for post in range(conn.n):
        for k in range(conn.indptr[post], conn.indptr[post + 1]):
            edges.append([post, conn.indices[k], conn.weights[k],
                          conn.signs[k], conn.transmitters[k]])
    existing = {(e[0], e[1]) for e in edges}
    attempts = max(100, len(edges) * 10)
    for _ in range(attempts):
        if len(edges) < 2:
            break
        i, j = rng.randrange(len(edges)), rng.randrange(len(edges))
        a, b = edges[i], edges[j]
        if a[0] == b[0] or a[1] == b[1]:
            continue
        new_a, new_b = (a[0], b[1]), (b[0], a[1])
        if new_a in existing or new_b in existing:
            continue
        if new_a[0] == new_a[1] or new_b[0] == new_b[1]:
            continue
        existing.discard((a[0], a[1])); existing.discard((b[0], b[1]))
        a[1], b[1] = b[1], a[1]
        existing.add(new_a); existing.add(new_b)
    incoming = [[] for _ in range(conn.n)]
    for post, pre, w, sign, nt in edges:
        incoming[post].append((pre, w, sign, nt))
    indptr, indices, weights, signs, nts = [0], [], [], [], []
    for lst in incoming:
        for pre, w, sign, nt in sorted(lst):
            indices.append(pre); weights.append(w); signs.append(sign); nts.append(nt)
        indptr.append(len(indices))
    out = _clone(conn, indices, weights, signs, nts)
    out.indptr = indptr
    return out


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
    """Baseline vs seeded shuffled controls for one sensory pattern."""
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
