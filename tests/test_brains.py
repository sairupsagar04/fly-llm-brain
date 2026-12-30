"""Phase 6 selectable brain: resolver, health, MaleCNS load/parity gate."""
import unittest
from pathlib import Path

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.server import health_payload

ROOT = Path(__file__).resolve().parent.parent


class TestResolveBrain(unittest.TestCase):
    def test_default_is_flywire(self):
        spec = resolve_brain(env={})
        self.assertEqual(spec["brain_source"], "flywire")
        self.assertIn("CC BY-NC", spec["license"])

    def test_env_malecns(self):
        spec = resolve_brain(env={"FLYBRAIN_BRAIN": " MaleCNS "})
        self.assertEqual(spec["brain_source"], "malecns")
        self.assertIn("CC BY 4.0", spec["license"])
        self.assertTrue(spec["connections"].endswith("connections.csv.gz.b64"))

    def test_flag_beats_env_and_invalid_raises(self):
        spec = resolve_brain("flywire", env={"FLYBRAIN_BRAIN": "malecns"})
        self.assertEqual(spec["brain_source"], "flywire")
        with self.assertRaises(ValueError):
            resolve_brain(env={"FLYBRAIN_BRAIN": "banana"})

    def test_explicit_missing_never_falls_back(self):
        with self.assertRaises(FileNotFoundError):
            resolve_brain("malecns", root=ROOT / "does-not-exist")

    def test_partial_custom_paths_raise(self):
        with self.assertRaises(ValueError):
            resolve_brain(connections="x.csv")


@unittest.skipUnless((ROOT / "data-malecns/connections.csv.gz.b64").exists(),
                     "MaleCNS extract not bundled")
class TestMaleCNSBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = resolve_brain("malecns")
        cls.conn = load_connectome(cls.spec["connections"],
                                   cls.spec["neurons"],
                                   source_label=cls.spec["source_label"])

    def test_extract_shape_and_channels(self):
        self.assertGreaterEqual(self.conn.n, 5000)
        self.assertLessEqual(self.conn.n, 20000)
        self.assertGreater(self.conn.edges, 100000)
        mods = self.conn.load_report["sensory_modalities"]
        for ch in ("looming", "vision_left", "vision_right",
                   "odor_left", "odor_right"):
            self.assertGreater(mods[ch], 0, ch)
        self.assertEqual(
            self.conn.load_report["motor_actions"]["escape_jump"], 2)

    def test_health_labels_malecns_not_flywire(self):
        h = health_payload(self.conn, None, False, brain_spec=self.spec)
        c = h["connectome"]
        self.assertEqual(c["brain_source"], "malecns")
        self.assertIn("CC BY 4.0", c["license"])
        self.assertIn("MaleCNS", c["attribution"])
        self.assertEqual(
            h["decoder_calibration"]["calibration_basis"],
            "flywire_gains_shared_until_malecns_parity")


if __name__ == "__main__":
    unittest.main()
