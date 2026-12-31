"""Neuron inspect / search / silence-list helpers (backend).

Inspect is a readout of the loaded extract only: type/role/side/
modality/action/transmitter come from the neuron file, inputs and
outputs from the CSR edges (post-normalised signed weights, as
loaded), activity from the caller's current activation vector
(rate activation, or normalised firing rate in spiking mode --
the caller labels which). Nothing is invented for a neuron that
is not in the extract: unknown ids raise KeyError, and search
returns only real matches.

Silencing itself lives in the sim engines
(``simulate``/``simulate_fast``/``simulate_spiking``
``silenced_ids=``): activation clamped to 0 every propagation
step (and in the carried initial vector / sensory input), so a
silenced neuron neither fires nor drives downstream. That is a
graph-level ablation. Two giant-fiber cuts exist and must never
be conflated: the *experiment* ``gf_cut``
(``flybrain.experiment.run_giant_fiber_experiment``, since
2026-12-31) is true silencing -- DNp01 ids passed as
``silenced_ids`` for warm-up and every trial step, payload
``ablation.kind == "true_silencing_clamp_in_propagation"``; the
*live server* ``gf_cut`` toggle is still readout-zeroing only
(DNp01 activity remains in the graph, its decoder pool is
zeroed). Payloads label which is which.
"""
from __future__ import annotations

from .connectome import Connectome, silenced_indices

# Outgoing adjacency is O(edges) to build; cache one per connectome
# (same pattern as spiking._outgoing / ablations edge arrays).
_OUTGOING_CACHE: dict = {}


def _outgoing(conn: Connectome):
    key = (id(conn), conn.n, conn.edges)
    out = _OUTGOING_CACHE.get(key)
    if out is None:
        # (post, weight, sign, transmitter) per pre index.
        out = [[] for _ in conn.neurons]
        for post in range(conn.n):
            for k in range(conn.indptr[post], conn.indptr[post + 1]):
                out[conn.indices[k]].append(
                    (post, conn.weights[k], conn.signs[k],
                     conn.transmitters[k]))
        _OUTGOING_CACHE.clear()
        _OUTGOING_CACHE[key] = out
    return out


def _summary(conn, i, activity=None, silenced_ids=()):
    n = conn.neurons[i]
    return {
        "id": n.id,
        "name": n.name,
        "type": n.name,  # cell type label from the extract
        "role": n.role,
        "side": n.side or None,
        "modality": n.modality or None,
        "action": n.action or None,
        "neurotransmitter": n.neurotransmitter or None,
        "neurotransmitter_kind": (
            "consensus_prediction_not_measurement"
            if "MaleCNS" in conn.source_label else "extract_label"),
        "activity": (None if activity is None
                     else round(float(activity[i]), 6)),
        "silenced": n.id in set(silenced_ids or ()),
    }


def inspect_neuron(conn: Connectome, neuron_id, activity=None,
                   silenced_ids=(), top_k=12) -> dict:
    """Full inspect payload for one neuron id.

    ``activity`` is the current activation vector (or None before
    the first tick -- reported as None, never a fabricated 0).
    Inputs/outputs are the strongest ``top_k`` edges by |weight|;
    ``contribution`` = weight * pre activity when activity is
    given, else None. Degrees are exact counts over all edges.
    """
    nid = str(neuron_id)
    if nid not in conn.index:
        raise KeyError(f"unknown neuron {nid}")
    i = conn.index[nid]
    top_k = max(0, int(top_k))
    inputs = []
    for k in range(conn.indptr[i], conn.indptr[i + 1]):
        pre = conn.indices[k]
        inputs.append((pre, conn.weights[k], conn.signs[k],
                       conn.transmitters[k]))
    outputs = list(_outgoing(conn)[i])

    def edge_rows(edges, other_key):
        rows = []
        for other, w, sign, nt in sorted(
                edges, key=lambda e: -abs(e[1]))[:top_k]:
            row = _summary(conn, other, activity, silenced_ids)
            row = {other_key: row.pop("id"), **row}
            row.update({
                "weight": round(float(w), 6),
                "sign": 1 if sign >= 0 else -1,
                "edge_transmitter": nt or None,
                "contribution": (
                    None if activity is None else round(
                        float(w) * float(activity[other])
                        if other_key == "pre_id" else
                        float(w) * float(activity[i]), 6)),
            })
            rows.append(row)
        return rows

    payload = _summary(conn, i, activity, silenced_ids)
    payload.update({
        "kind": "neuron_inspect_loaded_extract",
        "source_label": conn.source_label,
        "in_degree": len(inputs),
        "out_degree": len(outputs),
        "inputs": edge_rows(inputs, "pre_id"),
        "outputs": edge_rows(outputs, "post_id"),
        "top_k": top_k,
        "weights_note": "post-normalised signed weights as loaded "
                        "(rows sum to ~1 in |w|); sign from "
                        "predicted transmitter semantics, see "
                        "connectome loader",
        "activity_note": ("current activation vector value "
                          "(rate activation or spiking normalised "
                          "firing rate, per session mode); modelled "
                          "activity, wiring is the loaded extract"
                          if activity is not None else
                          "no tick yet in this session; activity "
                          "not fabricated"),
    })
    return payload


def search_neurons(conn: Connectome, query, activity=None,
                   silenced_ids=(), limit=25) -> dict:
    """Substring search over id/name/role/modality/action.

    Exact id and exact type-name matches rank first (so ``DNp01``
    returns the two giant fibers before any substring noise).
    """
    q = str(query or "").strip().lower()
    if not q:
        return {"query": query, "matches": [], "total": 0}
    ranked = []
    for i, n in enumerate(conn.neurons):
        fields = (n.id.lower(), n.name.lower(), n.role,
                  n.modality, n.action)
        if q == n.id.lower() or q == n.name.lower():
            rank = 0
        elif any(f.startswith(q) for f in fields if f):
            rank = 1
        elif any(q in f for f in fields if f):
            rank = 2
        else:
            continue
        ranked.append((rank, n.name, n.id, i))
    ranked.sort()
    limit = max(0, int(limit))
    return {
        "query": query,
        "total": len(ranked),
        "matches": [_summary(conn, i, activity, silenced_ids)
                    for _r, _n, _id, i in ranked[:limit]],
        "truncated": len(ranked) > limit,
    }


def neuron_ids_by_name(conn: Connectome, name) -> list[str]:
    """All ids with this exact cell-type name (e.g. DNp01, LC10a)."""
    return [n.id for n in conn.neurons if n.name == name]


def validate_silenced(conn: Connectome, silenced_ids) -> list[str]:
    """Silence list -> sorted unique ids; unknown ids raise."""
    return [conn.neurons[i].id
            for i in silenced_indices(conn, silenced_ids)]


def neuron_tools_info() -> dict:
    return {
        "inspect": "GET /neuron/{id}; WS {type: inspect_neuron, "
                   "id}; WS {type: search_neurons, query}",
        "silence": "WS {type: set_silenced, ids: [...]} / "
                   "{type: silence_neuron, id, silenced: bool} / "
                   "{type: clear_silenced}; activation clamped "
                   "to 0 every propagation step (graph-level "
                   "ablation; downstream loses the neuron's "
                   "drive). Experiment gf_cut uses this true "
                   "silencing for DNp01; live server gf_cut "
                   "toggle is readout-zeroing only -- labelled "
                   "separately, never conflated",
        "unknown_ids": "rejected and logged, never silently "
                       "ignored",
    }
