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

Phase 1 interface filtering: ``CommandFilter`` low-passes the decoded
commands (exponential moving average) with a small deadband so tick-to-tick
decoder jitter does not shake the body. This is actuator/interface
filtering, NOT biology and NOT decoder calibration (Phase 2): it cannot
create steering signal the readout does not contain, and the unfiltered
commands stay available (payload ``commands_raw``) for audit. Constants
are exposed via ``filter_info()`` in /health and every tick payload.
"""
from __future__ import annotations
import math

# Time constants (seconds) per core command. Escape is deliberately the
# fastest so filtering never meaningfully delays an escape response;
# turn is the slowest because its readout is the noisiest (2+2 neurons).
FILTER_TAU_S = {"turn": 0.14, "thrust_signed": 0.12, "escape": 0.045,
                "climb": 0.12, "walk": 0.12, "proboscis_extend": 0.12}
# Deadband is applied AFTER temporal smoothing, never before: clipping
# the raw input first would discard small directional cues before the EMA
# can accumulate them, whereas smoothing first lets a consistent weak cue
# build up in the filter state and only suppresses the *output* while the
# smoothed value is still negligible. Thresholds are kept well below the
# measured cruise turn bias (~0.022 on the FlyWire extract; sensitivity
# table in README.md) and MUST be revalidated against raw motor values
# when Phase 2 recalibrates decoder gains -- a x15 turn gain would make
# these thresholds effectively 15x smaller relative to signal, and any
# future gain reduction could deadband real steering away. The constants
# are exposed in /health + tick payloads for exactly that check.
FILTER_DEADBAND = {"turn": 0.004, "thrust_signed": 0.005, "escape": 0.004,
                   "climb": 0.005, "walk": 0.005, "proboscis_extend": 0.005}
_FILTERED_KEYS = tuple(FILTER_TAU_S)


def filter_info() -> dict:
    """Filter constants for /health + tick payload (honest labelling)."""
    return {
        "kind": "interface_lowpass_deadband_not_biology",
        "tau_s": dict(FILTER_TAU_S),
        "deadband": dict(FILTER_DEADBAND),
        "note": "EMA low-pass then output deadband on decoded commands; "
                "unfiltered values ride the payload as commands_raw. "
                "Not decoder calibration (Phase 2) and not a "
                "biological mechanism. Revalidate deadband against "
                "raw motor values after any Phase 2 gain change.",
    }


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


class CommandFilter:
    """EMA low-pass + deadband over decoded commands (interface filtering).

    Core keys (turn / thrust_signed / escape / climb / walk /
    proboscis_extend) are filtered independently with
    ``alpha = 1 - exp(-dt / tau)``; derived keys (left_turn, right_turn,
    thrust, dive, pitch) are recomputed from the filtered core so the
    payload can never disagree with itself. Deadband applies to the
    smoothed output only -- the internal EMA state always accumulates
    the raw input, so weak directional cues are not clipped before they
    can integrate. The first update after construction/reset seeds the
    state with that input, so startup/reset does not ramp thrust up
    from zero. ``reset(seed)`` with an explicit dict seeds from it
    instead (used by step-response tests and available to callers that
    know the resting command).
    """

    def __init__(self, tau_s=None, deadband=None):
        self.tau_s = dict(FILTER_TAU_S if tau_s is None else tau_s)
        self.deadband = dict(FILTER_DEADBAND if deadband is None else deadband)
        self._state: dict | None = None

    def reset(self, seed: dict | None = None):
        # Seed is raw (pre-deadband): deadband is an output stage only.
        self._state = None if seed is None else {
            k: float(seed.get(k, 0.0) or 0.0) for k in _FILTERED_KEYS}

    def _deadbanded(self, key, value):
        return 0.0 if abs(value) < self.deadband.get(key, 0.0) else value

    def update(self, commands: dict, dt: float) -> dict:
        if dt <= 0:
            raise ValueError("dt must be > 0")
        raw = {k: float(commands.get(k, 0.0) or 0.0)
               for k in _FILTERED_KEYS}
        if self._state is None:
            self._state = dict(raw)
        else:
            for k in _FILTERED_KEYS:
                alpha = 1.0 - math.exp(-dt / self.tau_s[k])
                self._state[k] += alpha * (raw[k] - self._state[k])
        # Deadband AFTER smoothing (see FILTER_DEADBAND note): the EMA
        # state above retains sub-threshold accumulation; only the
        # emitted command is zeroed while it remains negligible.
        smoothed = {k: self._deadbanded(k, self._state[k])
                    for k in _FILTERED_KEYS}
        turn = _clamp(smoothed["turn"])
        thrust_signed = _clamp(smoothed["thrust_signed"])
        out = dict(commands)
        out.update({
            "turn": turn,
            "left_turn": _clamp(-turn, 0.0, 1.0),
            "right_turn": _clamp(turn, 0.0, 1.0),
            "thrust": _clamp(thrust_signed, 0.0, 1.0),
            "thrust_signed": thrust_signed,
            "escape": _clamp(smoothed["escape"], 0.0, 1.0),
            "climb": _clamp(smoothed["climb"]),
            "dive": _clamp(-thrust_signed, 0.0, 1.0),
            "pitch": _clamp(-thrust_signed * 0.35, -0.65, 0.65),
            "walk": _clamp(smoothed["walk"], 0.0, 1.0),
            "proboscis_extend": _clamp(smoothed["proboscis_extend"],
                                       0.0, 1.0),
        })
        return out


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
