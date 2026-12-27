"""Real FlyWire FAFB v783 subcircuit extract (data-flywire/).

These tests pin the provenance and the qualitative dynamics measured
on the extract; they do not claim biological validity beyond that.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from flybrain.connectome import (channel_coverage, load_connectome,
                                 sensory_from_channels, simulate)
from flybrain.decoder import decode_motor


def load_fw():
    return load_connectome(
        ROOT / "data-flywire/connections.csv",
        ROOT / "data-flywire/neurons.json",
        source_label="FlyWire FAFB v783 subcircuit (CC BY-NC 4.0)")


class TestFlyWireExtract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = load_fw()
        cls.prov = json.loads(
            (ROOT / "data-flywire/provenance.json").read_text())

    def test_provenance_and_size(self):
        sel = self.prov["selection"]
        self.assertTrue(500 <= self.conn.n <= 2000)
        self.assertEqual(self.conn.n, sel["neurons_total"])
        self.assertEqual(self.conn.edges, sel["edges_written"])
        self.assertEqual(
            self.prov["connectivity_source"]["md5"],
            "f48f972d262323a102aed49af1396b8a")  # Zenodo 10676866 file
        self.assertIn("CC BY-NC 4.0", self.prov["license"])
        self.assertTrue((ROOT / "DATA_LICENSE.md").exists())

    def test_real_cell_types_present(self):
        names = {n.name for n in self.conn.neurons}
        for ct in ("LPLC2", "LC4", "DNp01", "DNa01", "DNa02"):
            self.assertIn(ct, names)
        self.assertTrue(any(n.startswith("ORN_") for n in names))

    def test_channels_dedicated_except_center_fallback(self):
        cov = channel_coverage(self.conn)
        for ch in ("vision_left", "vision_right", "looming",
                   "odor_left", "odor_right"):
            self.assertEqual(cov[ch], "dedicated", ch)
        self.assertEqual(cov["vision_center"], "left_right_fallback")
        inj = sensory_from_channels(self.conn, {"vision_center": 0.7})
        self.assertTrue(inj)  # centre drives LC4 left+right

    def test_signs_from_predicted_transmitters(self):
        sc = self.conn.load_report["sign_counts"]
        self.assertGreater(sc["excitatory"], 0)
        self.assertGreater(sc["inhibitory"], 0)
        self.assertEqual(sc["unknown"], 0)
        self.assertEqual(self.conn.load_report["isolated_neurons"], 0)

    def _motor(self, channels):
        sim = simulate(self.conn,
                       sensory_from_channels(self.conn, channels), steps=12)
        return sim.motor_readout(self.conn)

    def test_silence_is_zero(self):
        self.assertTrue(all(v == 0.0 for v in self._motor({}).values()))

    def test_looming_drives_escape_more_than_odor(self):
        loom = self._motor({"looming": 1.0})
        odor = self._motor({"odor_left": 1.0, "odor_right": 1.0})
        self.assertGreater(loom["escape_jump"], 0.03)
        self.assertGreater(loom["escape_jump"], odor["escape_jump"] * 3)
        self.assertGreater(decode_motor(loom)["escape"], 0.03)

    def test_odor_drives_flight(self):
        odor = self._motor({"odor_left": 1.0, "odor_right": 1.0})
        self.assertGreater(odor["flight"], 0.3)


class TestExtractorClassify(unittest.TestCase):
    def test_classify(self):
        import extract_flywire as ex
        self.assertEqual(ex.classify("LPLC2", "left"),
                         ("sensory", "looming"))
        self.assertEqual(ex.classify("LC4", "right"),
                         ("sensory", "vision_right"))
        self.assertEqual(ex.classify("ORN_VA1d", "left"),
                         ("sensory", "odor_left"))
        self.assertEqual(ex.classify("DNp01", "left"),
                         ("motor", "escape_jump"))
        self.assertEqual(ex.classify("DNa02", "right"),
                         ("motor", "turn_right"))
        self.assertEqual(ex.classify("DNp09", "left"), ("motor", "flight"))
        self.assertEqual(ex.classify("KCg", "left")[0], "interneuron")


class TestServerDefaultsToFlyWire(unittest.TestCase):
    def test_health_reports_flywire_and_license(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi not installed")
        from flybrain.server import create_app
        client = TestClient(create_app(use_llm=False))
        health = client.get("/health").json()
        self.assertIn("FlyWire FAFB v783",
                      health["connectome"]["source_label"])
        self.assertTrue(500 <= health["connectome"]["neurons"] <= 2000)
        self.assertIn("CC BY-NC 4.0", health["connectome"]["license"])
        self.assertIn("Dorkenwald", health["connectome"]["attribution"])


if __name__ == "__main__":
    unittest.main()
