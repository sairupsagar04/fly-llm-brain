"""Mission Mode: stimulus -> decision -> outcome, honestly scored.

Invariants: missions only set up a stimulus; success comes from
the existing sense->connectome->decoder pipeline (headless runs
below use the real MaleCNS extract); failure (timeout, bitter
choice, missed gate) is reported, never scripted away; escape
trial restores the user's gf_cut toggle; demo sequences all four.
"""
import unittest

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.missions import MISSIONS, MissionRunner, setup_world
from flybrain.server import Session, health_payload
from flybrain.world import World


def malecns():
    spec = resolve_brain("malecns")
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    conn.load_report["brain_source"] = "malecns"
    return conn


class TestMissionLayouts(unittest.TestCase):
    def test_layouts(self):
        forage = setup_world("forage")
        self.assertEqual([(f.kind, f.pos[0], f.pos[2])
                          for f in forage.foods],
                         [("sugar", -1.0, 0.0)])
        choice = setup_world("choice")
        self.assertEqual([f.kind for f in choice.foods],
                         ["sugar", "bitter"])
        obstacle = setup_world("obstacle")
        self.assertEqual(len(obstacle.obstacles), 6)
        self.assertEqual(obstacle.foods[0].kind, "sugar")
        escape = setup_world("escape")
        self.assertEqual(escape.foods, [])
        self.assertIsNone(escape.threat)  # spawns on mission clock

    def test_unknown_mission_ignored(self):
        runner = MissionRunner()
        self.assertIsNone(runner.start("teleport_to_food"))
        self.assertEqual(runner.phase, "idle")

    def test_timeout_is_failure_not_success(self):
        runner = MissionRunner()
        world = runner.start("forage")
        sensory = {"odor": 0.0, "odor_left": 0.0, "odor_right": 0.0,
                   "taste_sweet": 0.0, "feeding": 0.0, "prox": 0.0}
        commands = {"turn": 0.0, "escape": 0.0}
        for _ in range(int((MISSIONS["forage"]["timeout_s"] + 1) * 18)):
            runner.update(world, sensory, commands, "CRUISING", 1 / 18)
            if runner.phase != "running":
                break
        self.assertEqual(runner.phase, "failed")
        self.assertIn("time out", runner.reason)
        self.assertEqual(runner.score, 0)

    def test_bitter_choice_is_failure(self):
        runner = MissionRunner()
        world = runner.start("choice")
        sensory = {"odor": 0.8, "odor_left": 0.7, "odor_right": 0.8,
                   "taste_sweet": 0.0, "taste_bitter": 0.8,
                   "feeding": 0.0, "prox": 0.0}
        runner.update(world, sensory, {"turn": 0.5, "escape": 0.0},
                      "AVOIDING", 1 / 18)
        self.assertEqual(runner.phase, "failed")
        self.assertIn("chose bitter", runner.reason)

    def test_missed_gate_is_failure(self):
        runner = MissionRunner()
        world = runner.start("obstacle")
        sensory = {"odor": 0.0, "odor_left": 0.0, "odor_right": 0.0,
                   "taste_sweet": 0.0, "feeding": 0.0, "prox": 0.0}
        commands = {"turn": 0.0, "escape": 0.0}
        world.pos = [5.0, 1.6, 3.1]  # far right of gate 1 centre
        runner.update(world, sensory, commands, "CRUISING", 1 / 18)
        world.pos = [5.0, 1.6, 2.9]  # crosses gate plane outside
        runner.update(world, sensory, commands, "CRUISING", 1 / 18)
        self.assertEqual(runner.phase, "failed")
        self.assertIn("missed gate 1", runner.reason)


class TestMissionsLivePipeline(unittest.TestCase):
    """Headless end-to-end: real connectome, real body physics."""

    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def run_mission(self, mission_id, max_s=45):
        session = Session(self.conn, None)
        session.apply({"type": "start_mission", "mission": mission_id})
        payload = None
        for _ in range(int(max_s * 18)):
            payload = session.tick(1 / 18)
            if payload["mission"]["phase"] in ("success", "failed",
                                               "complete"):
                break
        return session, payload["mission"]

    def test_forage_lands_and_feeds(self):
        _, m = self.run_mission("forage")
        self.assertEqual(m["phase"], "success", m["reason"])
        self.assertGreater(m["score"], 0)
        self.assertGreater(len(m["trace"]), 10)

    def test_choice_picks_sugar(self):
        _, m = self.run_mission("choice")
        self.assertEqual(m["phase"], "success", m["reason"])
        self.assertLess(m["metrics"]["taste_bitter"], 0.65)

    def test_escape_intact_faster_than_cut_and_toggle_restored(self):
        session, m = self.run_mission("escape")
        self.assertEqual(m["phase"], "success", m["reason"])
        trials = m["metrics"]["trials"]
        self.assertLess(trials[0]["latency_ticks"],
                        trials[1]["latency_ticks"])
        self.assertFalse(session.gf_cut)  # user's toggle restored

    def test_obstacle_gates(self):
        _, m = self.run_mission("obstacle")
        self.assertEqual(m["phase"], "success", m["reason"])
        self.assertEqual(m["metrics"]["gates_passed"], 3)
        self.assertTrue(all(g["passed"] for g in m["gates"]))

    def test_demo_sequences_all_four(self):
        _, m = self.run_mission("demo", max_s=120)
        self.assertEqual(m["phase"], "complete", m["reason"])
        self.assertEqual([r["mission"] for r in m["demo_results"]],
                         ["forage", "escape", "choice", "obstacle"])
        self.assertTrue(all(r["success"] for r in m["demo_results"]),
                        m["demo_results"])
        self.assertGreater(m["score"], 0)

    def test_health_lists_missions(self):
        health = health_payload(self.conn, None, False)
        self.assertEqual(
            set(health["missions"]["missions"]),
            {"forage", "escape", "choice", "obstacle", "conflict", "chase"})


if __name__ == "__main__":
    unittest.main()
