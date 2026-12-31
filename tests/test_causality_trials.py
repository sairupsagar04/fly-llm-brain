"""Causality trace + viewer trials: measured, failure-first.

Invariants: pool means come from the loaded MaleCNS extract with
real counts (ORN/LPLC2/LC4/DNp01/DNa), taste has no pool and says
so, interface share is disclosed, viewer threat position is not
clamped, random trials are seed-reproducible, and failure/timeout
outcomes are recorded with numbers.
"""
import unittest

from flybrain.brains import resolve_brain
from flybrain.causality import TrialRunner, causality_info
from flybrain.connectome import load_connectome
from flybrain.server import Session, health_payload
from flybrain.world import World


def malecns():
    spec = resolve_brain("malecns")
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    conn.load_report["brain_source"] = "malecns"
    return conn


class TestCausalityTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def test_trace_pools_and_honesty(self):
        s = Session(self.conn, None)
        p = None
        for _ in range(6):
            p = s.tick(1 / 18)
        c = p["causality"]
        self.assertEqual(c["tick"], p["tick"])
        self.assertEqual(c["pools"]["orn_left"]["count"], 209)
        self.assertEqual(c["pools"]["orn_right"]["count"], 212)
        self.assertEqual(c["pools"]["lplc2"]["count"], 185)
        self.assertEqual(c["pools"]["lc4_left"]["count"], 71)
        self.assertEqual(c["pools"]["lc4_right"]["count"], 55)
        self.assertEqual(c["pools"]["dnp01"]["count"], 2)
        self.assertIsNotNone(c["pools"]["orn_left"]["mean"])
        # Taste: real 211-neuron gustatory pool (intensity only;
        # valence interface, never invented).
        self.assertEqual(c["taste_pool"]["count"], 211)
        self.assertIsNotNone(c["taste_pool"]["mean"])
        self.assertIn("valence", c["taste_pool"]["route"])
        # Split shares add up where signal exists; honesty stated.
        turn = c["components"]["turn"]
        if turn["interface_share"] is not None:
            self.assertAlmostEqual(
                turn["connectome_share"] + turn["interface_share"],
                1.0, places=3)
        self.assertIn("not the graph", c["honesty"])
        self.assertEqual(p["trial"]["phase"], "idle")

    def test_health_causality_info(self):
        info = causality_info()
        self.assertIn("viewer-placed", info["trials"]["placement"])
        h = health_payload(self.conn, None, False)
        self.assertIn("causality", h)


class TestViewerTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def test_far_viewer_threat_fails_honestly(self):
        s = Session(self.conn, None)
        s.apply({"type": "start_trial", "kind": "threat",
                 "pos": [20, 2, 20]})
        # Exact viewer point honoured, no pull-in clamp.
        self.assertEqual(s.world.threat, [20.0, 2.0, 20.0])
        p = None
        for _ in range(90):
            p = s.tick(1 / 18)
            if p["trial"]["phase"] != "running":
                break
        self.assertEqual(p["trial"]["phase"], "failed")
        self.assertIn("no escape response", p["trial"]["reason"])
        self.assertIsNone(
            p["trial"]["metrics"]["response_latency_ticks"])

    def test_random_trial_seed_reproducible(self):
        a, b = World.fresh(), World.fresh()
        ta, tb = TrialRunner(), TrialRunner()
        ta.start(a, "", None, randomise=True, seed=42)
        tb.start(b, "", None, randomise=True, seed=42)
        self.assertEqual(ta.kind, tb.kind)
        self.assertEqual(ta.target_pos, tb.target_pos)
        self.assertEqual(ta.payload()["seed"], 42)

    def test_food_trial_timeout_is_failure_with_numbers(self):
        s = Session(self.conn, None)
        s.apply({"type": "start_trial", "kind": "food",
                 "pos": [25, 0, -25]})
        # Fast-forward the measurement clock: outcome must be a
        # recorded timeout failure, never a scripted success.
        s.trial.elapsed_s = s.trial.timeout_s
        p = s.tick(1 / 18)
        self.assertEqual(p["trial"]["phase"], "failed")
        self.assertIn("timeout", p["trial"]["reason"])
        self.assertIsNotNone(p["trial"]["metrics"]["min_distance_m"])


if __name__ == "__main__":
    unittest.main()
