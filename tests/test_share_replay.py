"""Round 2: true GF silencing, conflict/chase, share/replay.

- set_gf_cut clamps DNp01 in-graph (pool mean exactly 0, merged
  with the user silenced set, user set survives restore).
- Fixed dt=1/18 regardless of caller dt; World seed plumbing.
- Export/import bundle + CSV carry seed/scenario/brain/mode/
  data_hash/git_sha; import warns on mismatch.
- Conflict logs escape-vs-feed; chase dot is client-movable and
  catchable through the normal pipeline.
"""
import unittest

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.missions import MISSIONS, setup_world
from flybrain.server import FIXED_DT, Session, data_hash, git_sha
from flybrain.world import World


def malecns():
    spec = resolve_brain("malecns")
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    conn.load_report["brain_source"] = "malecns"
    return conn


class TestWorldSeed(unittest.TestCase):
    def test_seed_plumbing_deterministic(self):
        a, b = World.fresh(seed=42), World.fresh(seed=42)
        self.assertEqual([a.rng.random() for _ in range(3)],
                         [b.rng.random() for _ in range(3)])
        self.assertEqual(World.fresh().seed, 11)  # historical default
        a.reseed(7)
        self.assertEqual(a.seed, 7)
        self.assertEqual(setup_world("conflict", seed=9).seed, 9)


class TestShareReplayLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def session(self):
        return Session(self.conn, None)

    def test_gf_cut_silences_dnp01_in_graph_and_merges(self):
        s = self.session()
        user = [n.id for n in self.conn.neurons
                if n.name == "LPLC2"][:1]
        s.apply({"type": "set_silenced", "ids": user})
        s.apply({"type": "set_gf_cut", "cut": True})
        s.apply({"type": "spawn_threat"})
        p = None
        for _ in range(20):
            p = s.tick(999.0)  # caller dt must be ignored
        self.assertTrue(p["gf_silenced_ids"])
        self.assertEqual(
            p["causality"]["pools"]["dnp01"]["mean"], 0.0)
        self.assertEqual(set(p["effective_silenced_ids"]),
                         set(user) | set(p["gf_silenced_ids"]))
        self.assertEqual(p["user_silenced_ids"], user)
        self.assertIn("silenced in graph", p["gf_cut_kind"])
        # Restore: user silencing survives, DNp01 active again.
        s.apply({"type": "set_gf_cut", "cut": False})
        for _ in range(20):
            p = s.tick()
        self.assertEqual(p["gf_silenced_ids"], [])
        self.assertEqual(p["user_silenced_ids"], user)
        self.assertNotEqual(
            p["causality"]["pools"]["dnp01"]["mean"], 0.0)

    def test_fixed_dt_and_export_import_roundtrip(self):
        s = self.session()
        s.apply({"type": "set_seed", "seed": 123})
        s.apply({"type": "start_mission", "mission": "conflict"})
        p1 = s.tick(5.0)
        self.assertEqual(p1["replay"]["fixed_dt_s"], FIXED_DT)
        self.assertAlmostEqual(s.world.time, FIXED_DT, places=9)
        s.apply({"type": "export_session", "format": "csv"})
        p = s.tick()
        bundle = p["session_export"]
        for key in ("seed", "scenario", "brain", "mode",
                    "data_hash", "git_sha"):
            self.assertIn(key, bundle)
            self.assertIn(f"# {key}=", p["session_export_csv"])
        self.assertEqual(bundle["seed"], 123)
        self.assertEqual(bundle["data_hash"], data_hash("malecns"))
        self.assertEqual(bundle["git_sha"], git_sha())
        # Import into a fresh session reproduces layout + seed.
        s2 = self.session()
        warnings = s2.import_session(bundle)
        self.assertEqual(warnings, [])
        self.assertEqual(s2.seed, 123)
        self.assertEqual(s2.world.seed, 123)
        self.assertEqual(len(s2.world.foods), len(s.world.foods))
        self.assertIsNotNone(s2.world.threat)
        # Mismatch is warned, never hidden.
        bad = {**bundle, "data_hash": "0" * 64, "brain": "flywire"}
        warnings = s2.import_session(bad)
        self.assertTrue(any("data_hash" in w for w in warnings))
        self.assertTrue(any("brain" in w for w in warnings))
        self.assertEqual(s2.import_session({"nope": 1})[0][:3],
                         "not")

    def test_conflict_logs_choice_and_chase_catches(self):
        self.assertIn("conflict", MISSIONS)
        self.assertIn("chase", MISSIONS)
        s = self.session()
        s.apply({"type": "start_mission", "mission": "conflict"})
        for _ in range(18 * 20):
            p = s.tick()
            if p["mission"]["phase"] in ("success", "failed"):
                break
        m = p["mission"]
        self.assertIn(m["metrics"]["choice"], ("escape", "feed"))
        self.assertEqual(m["metrics"]["chosen"],
                         m["metrics"]["choice"])
        self.assertIsNotNone(m["metrics"]["choice_at_s"])
        # Chase: client can move the dot, pipeline catches it.
        s = self.session()
        s.apply({"type": "start_mission", "mission": "chase"})
        s.apply({"type": "set_moving_dot",
                 "pos": [-1.5, 1.7, 2.5], "vel": [0.4, 0, 0]})
        for _ in range(18 * 30):
            p = s.tick()
            if p["mission"]["phase"] in ("success", "failed"):
                break
        self.assertEqual(p["mission"]["phase"], "success",
                         p["mission"]["reason"])
        self.assertIsNotNone(p["world"]["moving_dot"])


if __name__ == "__main__":
    unittest.main()
