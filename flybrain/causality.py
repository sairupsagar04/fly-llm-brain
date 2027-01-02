"""Live causality trace + viewer-placed trial measurement.

The trace is a readout, never a steering path. Every number comes
from the same tick's sensory channels, connectome activation vector,
decoder components and filtered commands. Pool means are computed
from neurons actually present in the loaded extract; a missing pool
is reported with count 0 / mean None instead of an invented value.

Taste is deliberately explicit: MaleCNS carries 211 gustatory-class
neurons, driven as one taste-intensity pool (max of sweet/bitter);
annotations have no sweet/bitter valence and there is no proboscis
motor pool, so valence reaches commands through labelled interface
terms only. FlyWire extract has no gustatory pool (count 0).

Viewer trials only place one stimulus and measure what the existing
sense -> connectome -> decoder -> body pipeline does. They do not
script a path or a win: timeout, no response, contact and choosing
bitter are all recorded as measured failures.
"""
from __future__ import annotations

import math
import random

from .world import Food, Obstacle, PLACED_OBSTACLE_DIMS, terrain_height

TRIAL_KINDS = ("food", "bitter", "threat", "obstacle")
TRIAL_TIMEOUT_S = {
    "food": 14.0,
    "bitter": 10.0,
    "threat": 4.0,
    "obstacle": 10.0,
}
# Response thresholds are measurement definitions, stated in payload.
RESPONSE_THRESHOLDS = {
    "food_odor": 0.18,
    "bitter_taste": 0.18,
    "threat_looming": 0.32,
    "threat_escape": 0.18,
    "obstacle_prox": 0.35,
    "turn": 0.08,
}


def _round(v, nd=4):
    return None if v is None else round(float(v), nd)


def _pool_indices(conn):
    """Cache named-pool indices on the connection object.

    Names/modalities/actions are extract labels. ORN pools are the
    sensory neurons labelled odor_left/right (their cell names are
    ORN_* in MaleCNS); LPLC2/LC4/DNp01/DNa are cell-type names;
    flight/turn/escape are motor-action pools.
    """
    cached = getattr(conn, "_causality_pool_indices", None)
    if cached is not None:
        return cached
    pools = {
        "orn_left": [], "orn_right": [], "lplc2": [], "lc4_left": [],
        "lc4_right": [], "dnp01": [], "dna_left": [], "dna_right": [],
        "flight_dn": [], "turn_left_pool": [], "turn_right_pool": [],
        "escape_pool": [], "gustatory": [],
        # 2027-01-02 odor audit: ALPN lateralises one-sided odor
        # (held-out 100/100, null p=0.0099) but fails bilateral
        # gradients, so it is a measured trace pool, NOT a
        # steering readout (docs/odor-lateralisation-audit.md).
        "alpn_left": [], "alpn_right": [],
        # Optic audit pools (docs/optic-audit.md).
        "ol_intrinsic_left": [], "ol_intrinsic_right": [],
        "tm_left": [], "tm_right": [],
    }
    for i, n in enumerate(conn.neurons):
        if n.modality == "gustatory":
            pools["gustatory"].append(i)
        if n.modality == "odor_left":
            pools["orn_left"].append(i)
        elif n.modality == "odor_right":
            pools["orn_right"].append(i)
        if n.name == "LPLC2":
            pools["lplc2"].append(i)
        elif n.name == "LC4":
            if n.side == "left":
                pools["lc4_left"].append(i)
            elif n.side == "right":
                pools["lc4_right"].append(i)
        if n.name == "DNp01":
            pools["dnp01"].append(i)
        if n.name in ("DNa01", "DNa02"):
            if n.side == "left":
                pools["dna_left"].append(i)
            elif n.side == "right":
                pools["dna_right"].append(i)
        if n.cell_class == "ALPN":
            if n.side == "left":
                pools["alpn_left"].append(i)
            elif n.side == "right":
                pools["alpn_right"].append(i)
        if n.super_class == "ol_intrinsic":
            if n.side == "left":
                pools["ol_intrinsic_left"].append(i)
            elif n.side == "right":
                pools["ol_intrinsic_right"].append(i)
        if n.name.startswith("Tm"):
            if n.side == "left":
                pools["tm_left"].append(i)
            elif n.side == "right":
                pools["tm_right"].append(i)
        if n.action == "flight":
            pools["flight_dn"].append(i)
        elif n.action == "turn_left":
            pools["turn_left_pool"].append(i)
        elif n.action == "turn_right":
            pools["turn_right_pool"].append(i)
        elif n.action == "escape_jump":
            pools["escape_pool"].append(i)
    conn._causality_pool_indices = pools
    return pools


def pool_means(conn, final) -> dict:
    """Population means for the named pools in this tick's vector."""
    out = {}
    for key, idx in _pool_indices(conn).items():
        out[key] = {
            "mean": _round(sum(float(final[i]) for i in idx) / len(idx))
            if idx else None,
            "count": len(idx),
        }
    return out


def _share(connectome: float, interface: float):
    denom = abs(connectome) + abs(interface)
    if denom <= 1e-12:
        return {"connectome_share": None, "interface_share": None}
    return {
        "connectome_share": _round(abs(connectome) / denom),
        "interface_share": _round(abs(interface) / denom),
    }


def causality_payload(*, tick, state, mode, brain_source, sensory,
                      channels, conn, final, components, commands,
                      commands_raw, gf_cut,
                      pure_connectome=False, silenced_ids=(),
                      gf_silenced_ids=()) -> dict:
    """One tick's sensor -> pool -> component -> command trace."""
    pools = pool_means(conn, final)
    turn = components.get("turn", {})
    escape = components.get("escape", {})
    thrust = components.get("thrust", {})
    proboscis = components.get("proboscis_extend", {})
    return {
        "kind": "live_causality_trace_measured_payload_values",
        "tick": tick,
        "state": state,
        "mode": mode,
        "brain_source": brain_source,
        "gf_cut": bool(gf_cut),
        "gf_cut_kind": ("DNp01 silenced in graph (activation "
                        "clamped to 0 every sim step; recurrent "
                        "effects removed, not readout zeroing)"
                        if gf_cut else "giant fiber intact"),
        "gf_silenced_ids": sorted(gf_silenced_ids or ()),
        "pure_connectome": bool(pure_connectome),
        "steering_mode": components.get("steering_mode"),
        "silenced_ids": sorted(silenced_ids or ()),
        "sensors": {
            k: _round(sensory.get(k, 0.0))
            for k in ("odor_left", "odor_right", "vision_left",
                      "vision_center", "vision_right", "looming",
                      "taste_sweet", "taste_bitter", "feeding",
                      "ground", "light")
        },
        "channels_injected": {
            k: _round(channels.get(k, 0.0))
            for k in ("odor_left", "odor_right", "vision_left",
                      "vision_center", "vision_right", "looming",
                      "gustatory", "mechanosensory")
        },
        "pools": pools,
        "taste_pool": {
            "mean": pools["gustatory"]["mean"],
            "count": pools["gustatory"]["count"],
            "label": ("gustatory pool (taste intensity; no "
                      "sweet/bitter valence in annotations)"
                      if pools["gustatory"]["count"] else
                      "no labelled gustatory pool in extract"),
            "route": ("taste intensity -> gustatory pool -> graph; "
                      "sweet/bitter valence -> labelled interface "
                      "terms (no proboscis motor pool)"
                      if pools["gustatory"]["count"] else
                      "modelled taste -> labelled interface terms only"),
        },
        "components": {
            "turn": {**{k: _round(v) for k, v in turn.items()
                        if isinstance(v, (int, float))},
                     **_share(turn.get("connectome", 0.0),
                              turn.get("interface_total", 0.0))},
            "escape": {**{k: _round(v) for k, v in escape.items()
                          if isinstance(v, (int, float))},
                       **_share(escape.get("connectome", 0.0),
                                escape.get("interface_total", 0.0))},
            "thrust": {**{k: _round(v) for k, v in thrust.items()
                          if isinstance(v, (int, float))},
                       **_share(thrust.get("connectome", 0.0),
                                thrust.get("interface_total", 0.0))},
            "proboscis_extend": {
                **{k: _round(v) for k, v in proboscis.items()
                   if isinstance(v, (int, float))},
                **_share(proboscis.get("connectome", 0.0),
                         proboscis.get("interface_total", 0.0)),
            },
        },
        "commands_raw": {
            k: _round(commands_raw.get(k, 0.0))
            for k in ("turn", "thrust_signed", "escape", "climb",
                      "proboscis_extend")
        },
        "commands": {
            k: _round(commands.get(k, 0.0))
            for k in ("turn", "thrust_signed", "escape", "climb",
                      "proboscis_extend")
        },
        "honesty": (
            "Pool means are this tick's connectome activations. "
            "Interface components are hand-set decoder terms, not "
            "connectome output and not biology; where their share "
            "is high, they — not the graph — dominate that command. "
            + ("PURE-CONNECTOME MODE: all interface steering terms "
               "are disabled (applied interface = 0); shares show "
               "what the graph alone produces, including failures "
               "(odor sign is interface-carried on MaleCNS). "
               if pure_connectome else "")
            + "Activity is modelled; wiring is the loaded extract."),
    }


def causality_info() -> dict:
    return {
        "trace": "sensor channels -> named pool means -> decoder "
                 "connectome/interface components -> filtered commands",
        "pools": ["ORN left/right (odor-labelled sensory)",
                  "LPLC2", "LC4 left/right", "DNp01",
                  "DNa01/DNa02 left/right", "flight DN pool", "gustatory (taste intensity)",
                  "ALPN left/right (odor audit pool, not a steering readout)",
                  "ol_intrinsic left/right", "Tm left/right"],
        "taste": "MaleCNS gustatory pool = taste intensity only "
                 "(211 neurons, no sweet/bitter valence in "
                 "annotations); valence interface only",
        "trials": {
            "kinds": list(TRIAL_KINDS),
            "placement": "viewer-placed anywhere or server-randomised",
            "outcome": "measured from world ground truth; failures "
                       "and timeouts are recorded, never scripted away",
            "thresholds": dict(RESPONSE_THRESHOLDS),
            "timeout_s": dict(TRIAL_TIMEOUT_S),
        },
    }


def _dist_xz(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


class TrialRunner:
    """One viewer/random stimulus, measured until outcome/timeout."""

    def __init__(self):
        self.phase = "idle"  # idle | running | success | failed
        self.kind = None
        self.source = None  # viewer | random
        self.seed = None
        self.target_pos = None
        self.target_id = None
        self.start_tick = 0
        self.elapsed_s = 0.0
        self.timeout_s = 0.0
        self.reason = ""
        self.metrics = {}
        self._start_pos = None
        self._start_heading = 0.0
        self._min_distance = None
        self._response_latency_ticks = None
        self._peak = {}
        self._contact = False
        self._gf_cut = False

    def stop(self):
        self.__init__()

    def start(self, world, kind, pos=None, *, randomise=False,
              seed=None, gf_cut=False):
        """Place the stimulus in the existing world; return log line.

        Viewer position is honoured as given (threats included — no
        pull-in clamp, so a far threat can honestly fail to trigger
        escape). Random trials choose kind/position server-side from
        a logged seed, around the fly but at a stated distance.
        """
        rng = random.Random(seed)
        if randomise:
            kind = rng.choice(TRIAL_KINDS)
            angle = rng.uniform(-math.pi, math.pi)
            dist = rng.uniform(2.5, 6.0) if kind != "threat" \
                else rng.uniform(1.2, 3.4)
            x = world.pos[0] + math.sin(angle) * dist
            z = world.pos[2] - math.cos(angle) * dist
            pos = [x, world.pos[1] + 0.3, z]
            self.source = "random"
            self.seed = seed
        else:
            self.source = "viewer"
            self.seed = None
        if kind not in TRIAL_KINDS or not pos or len(pos) < 3:
            return None
        x, z = float(pos[0]), float(pos[2])
        world.next_id += 1
        self.target_id = world.next_id
        if kind in ("food", "bitter"):
            food_kind = "sugar" if kind == "food" else "bitter"
            target = [x, terrain_height(x, z) + 0.32, z]
            world.foods = (world.foods + [
                Food(self.target_id, target, food_kind)])[-6:]
        elif kind == "obstacle":
            radius, height = PLACED_OBSTACLE_DIMS["rock"]
            target = [x, terrain_height(x, z), z]
            world.obstacles.append(Obstacle(
                self.target_id, target, radius, height, "rock"))
        else:  # threat: exact viewer point, no visibility clamp
            target = [x, float(pos[1]), z]
            world.threat = target
            world.threat_until = world.time + 3.2
        self.phase = "running"
        self.kind = kind
        self.target_pos = [round(v, 3) for v in target]
        self.start_tick = world.tick
        self.elapsed_s = 0.0
        self.timeout_s = TRIAL_TIMEOUT_S[kind]
        self.reason = ""
        self._start_pos = list(world.pos)
        self._start_heading = world.heading
        self._min_distance = math.dist(world.pos, target)
        self._response_latency_ticks = None
        self._peak = {}
        self._contact = False
        self._gf_cut = bool(gf_cut)
        self.metrics = self._base_metrics(world, None, None, None)
        return (f"{self.source} trial: {kind} placed at "
                f"({x:.1f}, {z:.1f})"
                + (f" seed={seed}" if randomise else "")
                + "; outcome measured, not scripted")

    def _base_metrics(self, world, sensory, commands, causality):
        dist = math.dist(world.pos, self.target_pos) \
            if self.target_pos else None
        return {
            "distance_m": _round(dist, 3),
            "min_distance_m": _round(self._min_distance, 3),
            "displacement_m": _round(
                math.dist(world.pos, self._start_pos), 3)
            if self._start_pos else None,
            "heading_change_rad": _round(
                _angle_diff(world.heading, self._start_heading), 3),
            "response_latency_ticks": self._response_latency_ticks,
            "gf_cut": self._gf_cut,
            "contact": self._contact,
            "peaks": {k: _round(v) for k, v in self._peak.items()},
        }

    def _finish(self, success, reason, world, sensory, commands,
                causality):
        self.phase = "success" if success else "failed"
        self.reason = reason
        self.metrics = self._base_metrics(
            world, sensory, commands, causality)
        return self.payload()

    def update(self, world, sensory, commands, state, causality, dt):
        if self.phase != "running":
            return self.payload()
        self.elapsed_s += dt
        ticks = world.tick - self.start_tick
        dist = math.dist(world.pos, self.target_pos)
        self._min_distance = min(self._min_distance, dist)
        comps = (causality or {}).get("components", {})
        values = {
            "odor": sensory.get("odor", 0.0),
            "taste_sweet": sensory.get("taste_sweet", 0.0),
            "taste_bitter": sensory.get("taste_bitter", 0.0),
            "feeding": sensory.get("feeding", 0.0),
            "looming": sensory.get("looming", 0.0),
            "prox": sensory.get("prox", 0.0),
            "turn_abs": abs(commands.get("turn", 0.0)),
            "escape": commands.get("escape", 0.0),
            "escape_connectome":
                comps.get("escape", {}).get("connectome", 0.0) or 0.0,
            "escape_interface":
                comps.get("escape", {}).get("interface_total", 0.0) or 0.0,
            "turn_connectome_abs":
                abs(comps.get("turn", {}).get("connectome", 0.0) or 0.0),
            "turn_interface_abs":
                abs(comps.get("turn", {}).get("interface_total", 0.0) or 0.0),
            "proboscis": commands.get("proboscis_extend", 0.0),
        }
        for k, v in values.items():
            self._peak[k] = max(self._peak.get(k, -math.inf), float(v))
        # First measured response, per kind. Latency is ticks from
        # placement to the stated threshold crossing.
        if self._response_latency_ticks is None:
            responded = (
                (self.kind == "food" and values["odor"] >=
                 RESPONSE_THRESHOLDS["food_odor"]) or
                (self.kind == "bitter" and values["taste_bitter"] >=
                 RESPONSE_THRESHOLDS["bitter_taste"]) or
                (self.kind == "threat" and
                 values["looming"] >= RESPONSE_THRESHOLDS["threat_looming"]
                 and values["escape"] >=
                 RESPONSE_THRESHOLDS["threat_escape"]) or
                (self.kind == "obstacle" and
                 values["prox"] >= RESPONSE_THRESHOLDS["obstacle_prox"]
                 and values["turn_abs"] >= RESPONSE_THRESHOLDS["turn"]))
            if responded:
                self._response_latency_ticks = ticks
        self.metrics = self._base_metrics(
            world, sensory, commands, causality)

        if self.kind == "food":
            if world.landed and world.landed_kind == "sugar" \
                    and dist < 0.8:
                return self._finish(
                    True,
                    f"landed/feeding at trial sugar after "
                    f"{self.elapsed_s:.1f}s; min distance "
                    f"{self._min_distance:.2f} m, peak odor "
                    f"{self._peak.get('odor', 0):.2f}",
                    world, sensory, commands, causality)
        elif self.kind == "bitter":
            if world.landed and dist < 0.8:
                return self._finish(
                    False,
                    "landed at/near bitter source — rejection failed",
                    world, sensory, commands, causality)
            # Success needs tasted bitter plus measured retreat:
            # distance grows at least 1 m from its minimum.
            if self._peak.get("taste_bitter", 0) >= \
                    RESPONSE_THRESHOLDS["bitter_taste"] \
                    and dist >= self._min_distance + 1.0:
                return self._finish(
                    True,
                    f"tasted bitter (peak "
                    f"{self._peak['taste_bitter']:.2f}) and retreated "
                    f"to {dist:.2f} m from {self._min_distance:.2f} m",
                    world, sensory, commands, causality)
        elif self.kind == "threat":
            if self._response_latency_ticks is not None:
                return self._finish(
                    True,
                    f"escape crossed {RESPONSE_THRESHOLDS['threat_escape']} "
                    f"in {self._response_latency_ticks} ticks "
                    f"(GF {'cut: DNp01 silenced in graph' if self._gf_cut else 'intact'}; peak "
                    f"connectome {self._peak.get('escape_connectome', 0):.3f}, "
                    f"interface {self._peak.get('escape_interface', 0):.3f})",
                    world, sensory, commands, causality)
            if world.time >= world.threat_until:
                return self._finish(
                    False,
                    f"threat expired with no escape response; peak "
                    f"looming {self._peak.get('looming', 0):.2f}, peak "
                    f"escape {self._peak.get('escape', 0):.2f} "
                    f"(GF {'cut: DNp01 silenced in graph' if self._gf_cut else 'intact'})",
                    world, sensory, commands, causality)
        elif self.kind == "obstacle":
            target = next((o for o in world.obstacles
                           if o.id == self.target_id), None)
            if target is not None:
                clearance = _dist_xz(world.pos, target.pos) \
                    - (target.radius + 0.18)
                self.metrics["clearance_m"] = _round(clearance, 3)
                if clearance <= 0.02 and \
                        world.pos[1] < target.pos[1] + target.height:
                    self._contact = True
                    self.metrics["contact"] = True
                    return self._finish(
                        False,
                        f"contacted trial obstacle; peak prox "
                        f"{self._peak.get('prox', 0):.2f}, peak |turn| "
                        f"{self._peak.get('turn_abs', 0):.2f}",
                        world, sensory, commands, causality)
                # Passed: fly is now farther than at closest approach
                # by 1.5 m after a measured avoidance response.
                if self._response_latency_ticks is not None \
                        and dist >= self._min_distance + 1.5:
                    return self._finish(
                        True,
                        f"avoided and cleared obstacle; min distance "
                        f"{self._min_distance:.2f} m, peak prox "
                        f"{self._peak.get('prox', 0):.2f}, response "
                        f"{self._response_latency_ticks} ticks",
                        world, sensory, commands, causality)
        if self.elapsed_s >= self.timeout_s:
            return self._finish(
                False,
                f"timeout {self.timeout_s:.0f}s: min distance "
                f"{self._min_distance:.2f} m, final {dist:.2f} m, "
                f"response latency "
                f"{self._response_latency_ticks if self._response_latency_ticks is not None else 'none'}",
                world, sensory, commands, causality)
        return self.payload()

    def payload(self):
        return {
            "phase": self.phase,
            "kind": self.kind,
            "source": self.source,
            "seed": self.seed,
            "target_pos": self.target_pos,
            "target_id": self.target_id,
            "elapsed_s": _round(self.elapsed_s, 2),
            "timeout_s": self.timeout_s,
            "reason": self.reason,
            "metrics": self.metrics,
            "thresholds": dict(RESPONSE_THRESHOLDS),
            "honesty": "Stimulus placement only; steering is the "
                       "live pipeline. Outcome measured from world "
                       "ground truth — failure/timeout shown.",
        }
