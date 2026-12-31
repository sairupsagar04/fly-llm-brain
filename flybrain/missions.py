"""Mission Mode: visible stimulus -> decision -> outcome tasks.

The free-roam sim read as "a random fly roaming" (Arc, 2026-12-30):
the connectome/interface pipeline was working, but no viewer could
see a decision. Missions fix the presentation, not the behaviour:
each mission only *sets up a stimulus* (food / threat / sugar-vs-
bitter / gates+rocks), then scores what the existing
sense -> connectome -> decoder -> body pipeline actually does.
Nothing here steers the fly, and nothing scripts success -- a
timeout, a bitter choice or a missed gate is reported as failure
with the measured reason.

Mission state lives server-side (single source of truth streamed
in every tick payload); the frontend HUD renders it and never
transitions it. Layouts were verified headlessly against the live
MaleCNS pipeline before shipping (forage lands ~12 s, choice lands
on sugar ~9 s, escape latency intact 1 tick vs cut 5 ticks,
obstacle gates crossed ~6 s) -- achievable, not guaranteed: mode,
brain source or a user-placed object can still make a run fail,
and the HUD says so when it does.
"""
from __future__ import annotations

import math

from .world import Food, Obstacle, World, terrain_height

MISSION_IDS = ("forage", "escape", "choice", "obstacle",
               "conflict", "chase")
DEMO_QUEUE = ["forage", "escape", "choice", "obstacle"]

MISSIONS = {
    "forage": {
        "title": "FORAGE",
        "objective": "Find the sugar by smell, land on it and feed "
                     "(proboscis out) before the timer ends.",
        "stimulus": "sugar odor plume (left antenna should read "
                    "stronger first)",
        "timeout_s": 35.0,
    },
    "escape": {
        "title": "ESCAPE TRIAL",
        "objective": "A looming threat strikes twice: giant fiber "
                     "intact, then cut. Escape fast both times; "
                     "the latency gap is the connectome's share.",
        "stimulus": "looming threat dead ahead, 1.7 m",
        "timeout_s": 20.0,
    },
    "choice": {
        "title": "SUGAR vs BITTER",
        "objective": "Sugar left, bitter right. Choose sugar: "
                     "land and feed. Tasting bitter up close "
                     "counts as the wrong choice.",
        "stimulus": "two odor plumes; valence only on taste "
                    "(gustatory pool carries taste intensity; "
                    "sweet/bitter valence is a labelled interface "
                    "term)",
        "timeout_s": 35.0,
    },
    "obstacle": {
        "title": "OBSTACLE COURSE",
        "objective": "Fly the three gates toward the sugar lure. "
                     "Vision must steer around the rocks; "
                     "collisions cost points, a missed gate fails.",
        "stimulus": "sugar lure beyond the gates + rock proximity "
                    "in the compound-eye channels",
        "timeout_s": 25.0,
    },
    "conflict": {
        "title": "CONFLICT: PREDATOR + FOOD",
        "objective": "Sugar and a looming predator appear at the "
                     "same time. The measured choice is logged: "
                     "escape (predator wins the decision) or feed "
                     "(food wins). Neither is scripted.",
        "stimulus": "sugar plume ahead-left + looming threat "
                    "dead ahead, simultaneously",
        "timeout_s": 15.0,
    },
    "chase": {
        "title": "CHASE THE DOT",
        "objective": "A small moving dot crosses the meadow "
                     "(the client may also move it with "
                     "set_moving_dot). Catch it: get within "
                     "0.9 m before the timer ends.",
        "stimulus": "moving scented dot -> vision + bilateral "
                    "odor channels (modelled lure; vision alone "
                    "reads as avoidance, measured; no looming, "
                    "no steering script)",
        "timeout_s": 25.0,
    },
}

# Gate planes for the obstacle course: (z, centre_x, radius).
GATES = [(3.0, -0.3, 1.3), (0.0, 0.3, 1.3), (-3.0, -0.3, 1.3)]
ESCAPE_THRESHOLD = 0.18
BETWEEN_S = 2.5  # demo banner dwell between missions


def _food(world: World, x: float, z: float, kind: str = "sugar"):
    world.next_id += 1
    world.foods.append(Food(
        world.next_id, [x, terrain_height(x, z) + 0.32, z], kind))


def _rock(world: World, x: float, z: float):
    world.next_id += 1
    world.obstacles.append(Obstacle(
        world.next_id, [x, terrain_height(x, z), z], 0.6, 1.15, "rock"))


def setup_world(mission_id: str, seed: int = 11) -> World:
    """Fresh world posed for one mission. Pose/layout only -- the
    pipeline does all flying from here."""
    w = World.fresh(seed=seed)
    w.obstacles, w.foods = [], []
    w.pos, w.vel, w.heading = [0.0, 1.6, 6.0], [0.0, 0.0, -1.0], 0.0
    w.threat, w.threat_until = None, 0.0
    if mission_id == "forage":
        _food(w, -1.0, 0.0, "sugar")
    elif mission_id == "choice":
        _food(w, -1.0, 0.0, "sugar")
        _food(w, 1.5, 0.0, "bitter")
    elif mission_id == "obstacle":
        for x, z in [(-1.8, 3), (1.2, 3), (-1.2, 0), (1.8, 0),
                     (-1.8, -3), (1.2, -3)]:
            _rock(w, x, z)
        _food(w, -1.0, -6.0, "sugar")  # lure beyond the gates
    elif mission_id == "conflict":
        # Both stimuli at once, from tick 0: sugar ahead-left and
        # a predator dead ahead. threat_until is long; the mission
        # clock (timeout) ends the trial, not threat expiry.
        _food(w, -0.8, 2.5, "sugar")
        w.threat = [0.0, 1.95, 4.3]
        w.threat_until = 999.0
    elif mission_id == "chase":
        # Dot starts ahead-left, drifting right across the view.
        w.moving_dot = [-1.5, 1.7, 2.5]
        w.moving_dot_vel = [0.4, 0.0, 0.0]
        w.moving_dot_turn = 0.5  # small orbit, stays catchable
    # escape: empty meadow; threat spawns on the mission clock.
    return w


class MissionRunner:
    """Server-side mission state machine. ``update`` is called once
    per tick after step_body with the same sensory/commands the
    payload reports, so scoring can never diverge from what the
    viewer sees."""

    def __init__(self):
        self.phase = "idle"  # idle|running|success|failed|between|complete
        self.mission_id: str | None = None
        self.demo = False
        self.queue: list[str] = []
        self.results: list[dict] = []
        self.elapsed = 0.0
        self.score = 0
        self.reason = ""
        self.stage = ""
        self.metrics: dict = {}
        self.trace: list[list[float]] = []
        self.desired_gf_cut: bool | None = None
        self.just_finished: str | None = None  # mission id, one tick
        self._between_left = 0.0
        self._prev_pos: list | None = None
        self._in_contact = False
        self._tick_count = 0
        # escape trial bookkeeping
        self._trial = 0
        self._trial_clock = 0.0
        self._threat_at: float | None = None
        self._latency: int | None = None
        self._trial_start_pos: list | None = None
        self.seed = 11
        self._choice = None
        self._choice_at_s = None
        self._peak_escape = 0.0
        self._peak_feeding = 0.0
        self._min_dot_distance = None

    # -- lifecycle -------------------------------------------------
    def start(self, mission_id: str, seed: int = 11) -> World | None:
        """Begin a mission (or the auto-demo). Returns the posed
        world for the session to adopt, or None for unknown ids."""
        self.seed = int(seed)
        if mission_id == "demo":
            self.demo = True
            self.queue = list(DEMO_QUEUE)
            self.results = []
            return self._begin(self.queue.pop(0))
        if mission_id not in MISSIONS:
            return None
        self.demo = False
        self.queue = []
        self.results = []
        return self._begin(mission_id)

    def _begin(self, mission_id: str) -> World:
        self.mission_id = mission_id
        self.phase = "running"
        self.elapsed = 0.0
        self.score = 0
        self.reason = ""
        self.stage = "searching"
        self.metrics = {}
        self.trace = []
        self.just_finished = None
        self._prev_pos = None
        self._in_contact = False
        self._tick_count = 0
        self._trial = 0
        self._trial_clock = 0.0
        self._threat_at = None
        self._latency = None
        self._trial_start_pos = None
        self._choice = None
        self._choice_at_s = None
        self._peak_escape = 0.0
        self._peak_feeding = 0.0
        self._min_dot_distance = None
        self._conflict_start = None
        if mission_id == "escape":
            self.stage = "trial 1/2: giant fiber intact — threat in 1.2 s"
            self.desired_gf_cut = False
            self.metrics = {"trials": []}
        elif mission_id == "obstacle":
            self.stage = "gate 1 of 3"
            self.metrics = {"gates_passed": 0, "collisions": 0}
        elif mission_id == "choice":
            self.stage = "smelling both plumes"
        elif mission_id == "conflict":
            self.stage = "predator + sugar together — which wins?"
            self.metrics = {"choice": None, "chosen": None}
        elif mission_id == "chase":
            self.stage = "dot moving — track it visually"
        else:
            self.stage = "searching (odor gradient)"
        return setup_world(mission_id, seed=self.seed)

    def stop(self):
        self.phase = "idle"
        self.mission_id = None
        self.demo = False
        self.queue = []
        self.desired_gf_cut = None
        self.stage = ""
        self.reason = "mission stopped by user"

    # -- per-tick scoring ------------------------------------------
    def update(self, world: World, sensory: dict, commands: dict,
               state: str, dt: float) -> World | None:
        """Advance scoring. Returns a replacement world when the
        demo moves to the next mission (or escape resets for trial
        2), else None. The session adopts it and resets brain
        state, exactly like a user reset."""
        self.just_finished = None
        if self.phase == "between":
            self._between_left -= dt
            if self._between_left <= 0 and self.queue:
                return self._begin(self.queue.pop(0))
            return None
        if self.phase != "running" or self.mission_id is None:
            return None
        self.elapsed += dt
        self._tick_count += 1
        if self._tick_count % 3 == 0 and len(self.trace) < 400:
            self.trace.append([round(v, 2) for v in world.pos])
        handler = getattr(self, f"_update_{self.mission_id}")
        replacement = handler(world, sensory, commands, state, dt)
        if self.phase == "running" and \
                self.elapsed >= MISSIONS[self.mission_id]["timeout_s"]:
            self._finish(False,
                         f"time out at {self.elapsed:.0f} s — "
                         f"objective not reached")
        self._prev_pos = list(world.pos)
        return replacement

    def _finish(self, success: bool, reason: str, score: int = 0):
        self.phase = "success" if success else "failed"
        self.reason = reason
        self.score = max(0, int(score)) if success else 0
        self.stage = "complete" if success else "failed"
        self.just_finished = self.mission_id
        if self.demo:
            self.results.append({
                "mission": self.mission_id, "success": success,
                "score": self.score, "reason": reason,
                "time_s": round(self.elapsed, 1)})
            if self.queue:
                self.phase = "between"
                self._between_left = BETWEEN_S
                self.stage = f"next: {MISSIONS[self.queue[0]]['title']}"
            else:
                self.phase = "complete"
                passed = sum(1 for r in self.results if r["success"])
                self.stage = (f"demo complete: {passed}/"
                              f"{len(self.results)} missions passed")
                self.score = sum(r["score"] for r in self.results)

    # -- individual missions ---------------------------------------
    def _update_forage(self, world, sensory, commands, state, dt):
        target = world.foods[0] if world.foods else None
        dist = math.dist(world.pos, target.pos) if target else 99.0
        self.metrics = {
            "distance_to_sugar_m": round(dist, 2),
            "odor_left": round(sensory["odor_left"], 3),
            "odor_right": round(sensory["odor_right"], 3),
            "taste_sweet": round(sensory.get("taste_sweet", 0), 3),
            "feeding": round(sensory.get("feeding", 0), 3),
        }
        if world.landed and world.landed_kind == "sugar":
            self._finish(
                True,
                f"landed and feeding (proboscis) at "
                f"{self.elapsed:.1f} s — odor gradient + taste "
                f"gated the landing, no steering script",
                score=1000 - self.elapsed * 12)
        elif sensory.get("taste_sweet", 0) > 0.25:
            self.stage = "tasting sugar — descending to land"
        elif sensory["odor"] > 0.35:
            self.stage = "tracking odor plume"
        else:
            self.stage = "searching (odor gradient)"
        return None

    def _update_choice(self, world, sensory, commands, state, dt):
        sweet = sensory.get("taste_sweet", 0.0)
        bitter = sensory.get("taste_bitter", 0.0)
        self.metrics = {
            "odor_left": round(sensory["odor_left"], 3),
            "odor_right": round(sensory["odor_right"], 3),
            "taste_sweet": round(sweet, 3),
            "taste_bitter": round(bitter, 3),
            "turn_command": round(commands["turn"], 3),
        }
        if world.landed and world.landed_kind == "sugar":
            self._finish(
                True,
                f"chose sugar, landed and feeding at "
                f"{self.elapsed:.1f} s (taste sweet {sweet:.2f} "
                f"vs bitter {bitter:.2f})",
                score=1000 - self.elapsed * 12)
        elif bitter > 0.65 and bitter > sweet:
            self._finish(
                False,
                f"chose bitter: taste_bitter {bitter:.2f} up "
                f"close — rejection came too late")
        elif bitter > 0.3:
            self.stage = "tasting bitter — rejecting, climbing away"
        elif sweet > 0.25:
            self.stage = "tasting sugar — descending to land"
        else:
            self.stage = "smelling both plumes"
        return None

    def _update_escape(self, world, sensory, commands, state, dt):
        self._trial_clock += dt
        label = "intact" if self._trial == 0 else "cut"
        if self._threat_at is None and self._trial_clock >= 1.2:
            world.threat = [world.pos[0] + math.sin(world.heading) * 1.7,
                            world.pos[1] + 0.35,
                            world.pos[2] - math.cos(world.heading) * 1.7]
            world.threat_until = world.time + 3.2
            self._threat_at = self._trial_clock
            self._trial_start_pos = list(world.pos)
            self._latency = None
            self.stage = (f"trial {self._trial + 1}/2 ({label}): "
                          f"THREAT — escape!")
        if self._threat_at is not None:
            ticks_since = round((self._trial_clock - self._threat_at) / dt)
            if self._latency is None and \
                    commands["escape"] > ESCAPE_THRESHOLD:
                self._latency = max(1, ticks_since)
            disp = math.dist(world.pos, self._trial_start_pos)
            self.metrics["current_trial"] = {
                "condition": label,
                "latency_ticks": self._latency,
                "escape_command": round(commands["escape"], 3),
                "displacement_m": round(disp, 2),
            }
            if self._trial_clock - self._threat_at >= 3.0:
                self.metrics["trials"].append({
                    "condition": label,
                    "latency_ticks": self._latency,
                    "latency_sim_ms": (None if self._latency is None
                                       else round(self._latency * 55.6)),
                    "displacement_m": round(disp, 2),
                })
                if self._trial == 0:
                    # Trial 2 setup: same pose, giant fiber cut.
                    # The pose reset is trial setup, labelled in
                    # the HUD stage -- not flight.
                    self._trial = 1
                    self._trial_clock = 0.0
                    self._threat_at = None
                    self._latency = None
                    self.desired_gf_cut = True
                    self.stage = ("trial 2/2: giant fiber CUT "
                                  "(DNp01 silenced in graph, "
                                  "recurrent effects removed) "
                                  "— threat in 1.2 s")
                    return setup_world("escape", seed=self.seed)
                intact, cut = self.metrics["trials"]
                self.desired_gf_cut = None  # session restores user's
                li, lc = intact["latency_ticks"], cut["latency_ticks"]
                if li is not None and lc is not None and li < lc \
                        and intact["displacement_m"] > 2.0:
                    self._finish(
                        True,
                        f"escaped both trials; latency intact "
                        f"{li} ticks vs cut {lc} ticks — the gap "
                        f"is the giant fiber's contribution "
                        f"(interface term unchanged)",
                        score=700 + (lc - li) * 60)
                else:
                    self._finish(
                        False,
                        f"latency intact {li} vs cut {lc} ticks, "
                        f"displacement {intact['displacement_m']} m "
                        f"— no clean giant-fiber advantage this run")
        return None

    def _update_obstacle(self, world, sensory, commands, state, dt):
        passed = self.metrics.get("gates_passed", 0)
        # Collision contact (edge-triggered): inside an obstacle
        # cylinder below its top. The body clamp prevents
        # penetration, so contact = touching the boundary.
        contact = any(
            math.hypot(world.pos[0] - o.pos[0],
                       world.pos[2] - o.pos[2]) < o.radius + 0.2
            and world.pos[1] < o.pos[1] + o.height
            for o in world.obstacles)
        if contact and not self._in_contact:
            self.metrics["collisions"] = \
                self.metrics.get("collisions", 0) + 1
        self._in_contact = contact
        self.metrics["prox"] = round(sensory.get("prox", 0), 3)
        if self._prev_pos is not None and passed < len(GATES):
            gz, gx, gr = GATES[passed]
            if self._prev_pos[2] > gz >= world.pos[2]:
                if abs(world.pos[0] - gx) <= gr:
                    passed += 1
                    self.metrics["gates_passed"] = passed
                    if passed >= len(GATES):
                        coll = self.metrics.get("collisions", 0)
                        self._finish(
                            True,
                            f"all 3 gates in {self.elapsed:.1f} s "
                            f"with {coll} rock contact(s) — vision "
                            f"avoidance + odor lure, path traced",
                            score=900 - coll * 120 - self.elapsed * 8)
                    else:
                        self.stage = f"gate {passed + 1} of 3"
                else:
                    self._finish(
                        False,
                        f"missed gate {passed + 1}: crossed its "
                        f"plane at x={world.pos[0]:.1f}, gate "
                        f"centre x={gx} ±{gr}")
        return None


    def _update_conflict(self, world, sensory, commands, state, dt):
        """Predator + food simultaneously; log the measured choice.

        Escape is credited only on a real escape command plus
        displacement away from the start; feed only on landing /
        strong feeding. Whichever happens first is the choice --
        recorded in metrics either way, including on failure.
        """
        sugar = world.foods[0] if world.foods else None
        dist_sugar = (math.dist(world.pos, sugar.pos)
                      if sugar else None)
        start = getattr(self, "_conflict_start", None)
        if start is None:
            self._conflict_start = list(world.pos)
            start = self._conflict_start
        displacement = math.dist(world.pos, start)
        self._peak_escape = max(self._peak_escape,
                                float(commands.get("escape", 0.0)))
        self._peak_feeding = max(
            self._peak_feeding, float(sensory.get("feeding", 0.0)))
        feeding_now = bool(world.landed
                           and world.landed_kind == "sugar") or \
            sensory.get("feeding", 0.0) > 0.65
        escaping_now = (commands.get("escape", 0.0)
                        > ESCAPE_THRESHOLD and displacement > 1.2)
        self.metrics = {
            "choice": self._choice,
            "chosen": self._choice,
            "choice_at_s": self._choice_at_s,
            "peak_escape_command": round(self._peak_escape, 3),
            "peak_feeding": round(self._peak_feeding, 3),
            "escape_command": round(commands.get("escape", 0.0), 3),
            "feeding": round(sensory.get("feeding", 0.0), 3),
            "looming": round(sensory.get("looming", 0.0), 3),
            "odor": round(sensory.get("odor", 0.0), 3),
            "distance_to_sugar_m": (round(dist_sugar, 2)
                                    if dist_sugar is not None
                                    else None),
            "displacement_m": round(displacement, 2),
            "landed": bool(world.landed),
        }
        if self._choice is None and (escaping_now or feeding_now):
            # If both cross on the same tick, the stronger
            # normalised signal is the logged choice; both peaks
            # stay in metrics so the tie is auditable.
            if escaping_now and feeding_now:
                self._choice = ("escape" if self._peak_escape
                                >= self._peak_feeding else "feed")
            else:
                self._choice = "escape" if escaping_now else "feed"
            self._choice_at_s = round(self.elapsed, 2)
            self.metrics["choice"] = self._choice
            self.metrics["chosen"] = self._choice
            self.metrics["choice_at_s"] = self._choice_at_s
            if self._choice == "escape":
                self._finish(
                    True,
                    f"CHOSE ESCAPE at {self.elapsed:.1f} s: peak "
                    f"escape {self._peak_escape:.2f}, displacement "
                    f"{displacement:.1f} m, peak feeding "
                    f"{self._peak_feeding:.2f} — predator beat food",
                    score=800 - self.elapsed * 20)
            else:
                self._finish(
                    False,
                    f"CHOSE FEED at {self.elapsed:.1f} s despite "
                    f"the predator: peak feeding "
                    f"{self._peak_feeding:.2f}, peak escape "
                    f"{self._peak_escape:.2f}, sugar distance "
                    f"{dist_sugar:.1f} m — food beat predator "
                    f"(measured, not scripted)")
        elif sensory.get("looming", 0.0) > 0.32:
            self.stage = "predator looming + sugar smelled — deciding"
        return None

    def _update_chase(self, world, sensory, commands, state, dt):
        dist = sensory.get("moving_dot_distance_m")
        if dist is None and world.moving_dot:
            dist = math.dist(world.pos, world.moving_dot)
        if dist is not None:
            self._min_dot_distance = dist if \
                self._min_dot_distance is None else min(
                    self._min_dot_distance, dist)
        self.metrics = {
            "dot_distance_m": (round(dist, 2)
                               if dist is not None else None),
            "min_dot_distance_m": (
                round(self._min_dot_distance, 2)
                if self._min_dot_distance is not None else None),
            "dot_strength": round(
                sensory.get("moving_dot_strength", 0.0), 3),
            "dot_side": round(sensory.get("moving_dot_side", 0.0), 3),
            "turn_command": round(commands.get("turn", 0.0), 3),
            "dot_pos": ([round(v, 2) for v in world.moving_dot]
                        if world.moving_dot else None),
        }
        if dist is not None and dist < 0.9:
            self._finish(
                True,
                f"caught the moving dot at {self.elapsed:.1f} s "
                f"(distance {dist:.2f} m) — vision+odor lure channels",
                score=900 - self.elapsed * 15)
        elif dist is not None and dist < 1.5:
            self.stage = "closing on the dot"
        return None

    # -- payload ----------------------------------------------------
    def payload(self) -> dict:
        meta = MISSIONS.get(self.mission_id or "", {})
        timeout = meta.get("timeout_s", 0.0)
        targets = []
        if self.mission_id == "forage":
            targets = [{"pos": [-1.0, 0.32, 0.0], "kind": "sugar",
                        "label": "SUGAR"}]
        elif self.mission_id == "choice":
            targets = [{"pos": [-1.0, 0.32, 0.0], "kind": "sugar",
                        "label": "SUGAR"},
                       {"pos": [1.5, 0.32, 0.0], "kind": "bitter",
                        "label": "BITTER"}]
        elif self.mission_id == "obstacle":
            targets = [{"pos": [-1.0, 0.32, -6.0], "kind": "sugar",
                        "label": "LURE"}]
        elif self.mission_id == "conflict":
            targets = [{"pos": [-0.8, 0.32, 2.5], "kind": "sugar",
                        "label": "SUGAR"},
                       {"pos": [0.0, 1.95, 4.3], "kind": "threat",
                        "label": "PREDATOR"}]
        elif self.mission_id == "chase":
            targets = [{"pos": [-1.5, 1.7, 2.5], "kind": "dot",
                        "label": "DOT"}]
        return {
            "phase": self.phase,
            "mission": self.mission_id,
            "title": meta.get("title"),
            "objective": meta.get("objective"),
            "stimulus": meta.get("stimulus"),
            "stage": self.stage,
            "elapsed_s": round(self.elapsed, 1),
            "timeout_s": timeout,
            "remaining_s": round(max(0.0, timeout - self.elapsed), 1),
            "score": self.score,
            "reason": self.reason,
            "metrics": self.metrics,
            "targets": targets,
            "gates": ([{"z": gz, "x": gx, "radius": gr,
                        "passed": i < self.metrics.get(
                            "gates_passed", 0)}
                       for i, (gz, gx, gr) in enumerate(GATES)]
                      if self.mission_id == "obstacle" else []),
            "trace": self.trace,
            "demo": self.demo,
            "demo_queue": list(self.queue),
            "demo_results": list(self.results),
            "honesty": "Mission sets the stimulus and scores the "
                       "outcome only. Steering is the existing "
                       "sense->connectome->decoder pipeline "
                       "(connectome + labelled interface term); "
                       "failure is shown, never scripted away.",
        }


def missions_info() -> dict:
    return {
        "missions": {mid: {"title": m["title"],
                           "objective": m["objective"],
                           "timeout_s": m["timeout_s"]}
                     for mid, m in MISSIONS.items()},
        "demo_queue": DEMO_QUEUE,
        "mutations": ["start_mission", "stop_mission"],
        "scoring": "server-side from world ground truth + the same "
                   "sensory/commands the payload reports",
    }
