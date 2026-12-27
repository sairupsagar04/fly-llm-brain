"""Motor readout -> continuous flight commands (the actuator decoder).

The connectome outputs action scores (flight, stop, turn_left, ...).
This decoder is the only place those become body commands, using
opponent differences so inhibitory competition in the graph shows up
as steering instead of co-firing display scores:

  turn   = turn_right - turn_left        (-1 left .. +1 right)
  thrust = flight - stop                 (-1 stop .. +1 full flight)
  escape = escape_jump                   (0..1, floored)
  climb  = flight - walk  (proxy)        pitch derived from thrust

Missing actions read as 0.0 -- never invented. ``raw`` keeps the
original readout for display/audit.
"""
from __future__ import annotations


def _clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, float(v)))


def decode_motor(motor: dict) -> dict:
    g = lambda k: float(motor.get(k, 0.0) or 0.0)
    turn = _clamp(g("turn_right") - g("turn_left"))
    thrust = _clamp(g("flight") - g("stop"))
    escape = _clamp(g("escape_jump"), 0.0, 1.0)
    walk = _clamp(g("walk"), 0.0, 1.0)
    proboscis = _clamp(g("proboscis_extend"), 0.0, 1.0)
    return {
        "turn": turn,
        "left_turn": _clamp(-turn, 0.0, 1.0),
        "right_turn": _clamp(turn, 0.0, 1.0),
        "thrust": _clamp(thrust, 0.0, 1.0),
        "thrust_signed": thrust,
        "escape": escape,
        "climb": _clamp(g("flight") - g("walk")),
        "dive": _clamp(g("stop") - g("flight"), 0.0, 1.0),
        "pitch": _clamp(-thrust * 0.35, -0.65, 0.65),
        "walk": walk,
        "proboscis_extend": proboscis,
        "raw": dict(motor),
    }


def pathways_payload(conn, sim, top_k=14) -> dict:
    """Data-driven mini-graph payload: real top contributing edges.

    Nodes are the neurons appearing in the strongest w*a_pre edges plus
    the top motor chain, each with role + final activation. Edges carry
    sign (+1 excitatory / -1 inhibitory) and contribution, so the UI
    colours by actual synaptic sign, not a hard-coded diagram.
    """
    from .ablations import top_pathways
    tp = top_pathways(conn, sim, top_k=top_k)
    final = sim.final
    nodes: dict[str, dict] = {}

    def add(nid):
        if nid not in nodes and nid in conn.index:
            n = conn.neurons[conn.index[nid]]
            nodes[nid] = {
                "id": nid, "role": n.role,
                "label": n.modality or n.action or n.name or nid,
                "activation": round(float(final[conn.index[nid]]), 4),
            }
    edges = []
    for e in tp["top_edges"]:
        add(e["pre"]); add(e["post"])
        edges.append({
            "pre": e["pre"], "post": e["post"],
            "weight": round(float(e["weight"]), 4),
            "sign": 1 if e["sign"] >= 0 else -1,
            "transmitter": e.get("transmitter", ""),
            "contribution": round(float(e["contribution"]), 4),
        })
    for step in tp["top_motor_chain"]:
        add(step["id"])
    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "top_motor_chain": [s["id"] for s in tp["top_motor_chain"]],
        "caveat": tp["caveat"],
        "source": "connectome_top_pathways",
    }
