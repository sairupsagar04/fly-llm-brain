"""Phase 6 selectable brain: resolver, health, MaleCNS load/parity gate."""
import unittest
from pathlib import Path

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.server import health_payload

ROOT = Path(__file__).resolve().parent.parent


class TestResolveBrain(unittest.TestCase):
    def test_default_is_malecns_after_parity(self):
        spec = resolve_brain(env={})
        self.assertEqual(spec["brain_source"], "malecns")
        self.assertIn("CC BY 4.0", spec["license"])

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
            "measured_on_malecns_extract_cruise_escape_baseline")


if __name__ == "__main__":
    unittest.main()


class TestMaleCNSParityGate(unittest.TestCase):
    """Phase 6 gate re-run 2026-12-30 after measured cruise escape
    baseline calibration + vectorised spiking. Same protocol as
    test_sensitivity: persistent ticks, inhibitory_gain 0.6,
    CommandFilter 18 Hz. Measured: rate cruise escape 0.000,
    looming 0.949; spiking cruise 0.015, looming 0.982; odor
    -0.522/+0.480 rate, vision +0.381/-0.410 rate (signs preserved
    both modes). Tick medians on the VM: rate ~3.5 ms, spiking
    ~17 ms (budget 55.6 ms) -- timing asserted loosely (<55 ms
    median) only as a regression guard, not a benchmark claim."""

    @classmethod
    def setUpClass(cls):
        spec = resolve_brain("malecns")
        cls.conn = load_connectome(spec["connections"], spec["neurons"],
                                   source_label=spec["source_label"])
        cls.conn.load_report["brain_source"] = "malecns"

    def steady(self, channels, mode, ticks=40):
        import time
        from flybrain.connectome import sensory_from_channels
        from flybrain.decoder import (RATE_INHIBITORY_GAIN,
                                      SPIKING_INHIBITORY_GAIN,
                                      CommandFilter, decode_calibrated)
        from flybrain.fast import simulate_fast
        from flybrain.spiking import simulate_spiking
        from tests.test_causality import DT
        act = state = None
        filt = CommandFilter()
        times = []
        for _ in range(ticks):
            inj = sensory_from_channels(self.conn, channels)
            t0 = time.perf_counter()
            if mode == "rate":
                sim = simulate_fast(
                    self.conn, inj, steps=4, initial=act,
                    inhibitory_gain=RATE_INHIBITORY_GAIN)
                act = list(sim.final)
            else:
                sim = simulate_spiking(
                    self.conn, inj, steps=20,
                    inhibitory_gain=SPIKING_INHIBITORY_GAIN, state=state)
                state = sim.state
            times.append((time.perf_counter() - t0) * 1000)
            raw = decode_calibrated(
                sim.motor_population_readout(self.conn), channels,
                brain_source="malecns", mode=mode)
            filtered = filt.update(raw, DT)
        times.sort()
        return filtered, raw, times[len(times) // 2]

    def test_parity_both_modes(self):
        from tests.test_causality import CRUISE, LOOMING_WORLD
        for mode in ("rate", "spiking"):
            cruise, raw, median_ms = self.steady(CRUISE, mode)
            self.assertLess(cruise["escape"], 0.05, mode)
            self.assertGreater(cruise["thrust_signed"], 0.05, mode)
            self.assertLess(median_ms, 55.0, mode)
            esc = raw["components"]["escape"]
            self.assertGreater(esc["baseline_subtracted"], 0.1, mode)
            self.assertIn("not_biology", esc["calibration_kind"], mode)
            looming, _, _ = self.steady(LOOMING_WORLD, mode)
            self.assertGreater(looming["escape"], 0.3, mode)
            odor_l, _, _ = self.steady({**CRUISE, "odor_left": 1.0}, mode)
            odor_r, _, _ = self.steady({**CRUISE, "odor_right": 1.0}, mode)
            self.assertLess(odor_l["turn"], -0.15, mode)
            self.assertGreater(odor_r["turn"], 0.15, mode)
            vis_l, _, _ = self.steady({**CRUISE, "vision_left": 1.0}, mode)
            vis_r, _, _ = self.steady({**CRUISE, "vision_right": 1.0}, mode)
            self.assertGreater(vis_l["turn"], 0.15, mode)
            self.assertLess(vis_r["turn"], -0.15, mode)
