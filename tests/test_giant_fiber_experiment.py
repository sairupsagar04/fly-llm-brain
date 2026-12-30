"""Giant-fiber experiment / validation / honesty (video features).

Invariants: paired intact-vs-cut trials, interface term identical
across conditions (delta is connectome only), cut delays escape,
CSV round-trips, live gf_cut toggle zeroes DNp01 component while
interface looming stays, sugar/bitter proboscis terms present.
"""
import unittest

from flybrain.brains import resolve_brain
from flybrain.connectome import load_connectome
from flybrain.decoder import decode_calibrated
from flybrain.experiment import (VALIDATION_PANEL, experiment_csv,
                                 gf_neuron_ids, honesty_info,
                                 run_giant_fiber_experiment)
from flybrain.server import Session, health_payload


def malecns():
    spec = resolve_brain("malecns")
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])
    conn.load_report["brain_source"] = "malecns"
    return conn


class TestGiantFiberExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()
        cls.result = run_giant_fiber_experiment(
            cls.conn, "malecns", ramp_ticks=(2, 16), trials_per_cell=3)

    def test_gf_neurons_present(self):
        self.assertEqual(len(gf_neuron_ids(self.conn)), 2)

    def test_cut_delays_and_interface_unchanged(self):
        for row in self.result["summary"]:
            self.assertGreater(
                row["delta"]["latency_ticks_median_cut_minus_intact"], 0)
            self.assertEqual(
                row["delta"]["peak_escape_interface_cut_minus_intact"], 0.0)
            self.assertLess(
                row["delta"]["peak_escape_connectome_cut_minus_intact"], 0)
            self.assertEqual(row["gf_intact"]["escape_probability"], 1.0)

    def test_paired_seeds_and_csv(self):
        trials = self.result["trials"]
        intact = sorted(t["seed"] for t in trials
                        if t["condition"] == "gf_intact")
        cut = sorted(t["seed"] for t in trials
                     if t["condition"] == "gf_cut")
        self.assertEqual(intact, cut)
        csv_text = experiment_csv(self.result)
        lines = csv_text.strip().splitlines()
        self.assertEqual(len(lines), len(trials) + 1)
        self.assertIn("latency_ticks", lines[0])
        self.assertIn("peak_escape_interface", lines[0])

    def test_validation_and_honesty_metadata(self):
        dois = {r["doi"] for r in VALIDATION_PANEL}
        self.assertIn("10.1038/nn.3741", dois)
        self.assertIn("10.1152/jn.00073.2009", dois)
        self.assertIn("10.1016/j.cub.2019.01.079", dois)
        honesty = honesty_info("malecns")
        joined = " ".join(honesty["made_up"]).lower()
        self.assertIn("interface", joined)
        self.assertIn("predicted", joined)
        self.assertIn("does not steer alone", joined)
        health = health_payload(self.conn, None, False,
                                brain_spec={"brain_source": "malecns"})
        self.assertEqual(len(health["giant_fiber"]["neurons"]), 2)
        self.assertTrue(health["validation_panel"])
        self.assertEqual(health["honesty"]["title"], "What I made up")

    def test_live_gf_cut_toggle(self):
        s = Session(self.conn, None)
        for _ in range(5):
            p = s.tick(1 / 18)
        self.assertFalse(p["gf_cut"])
        s.apply({"type": "set_gf_cut", "cut": True})
        p = s.tick(1 / 18)
        self.assertTrue(p["gf_cut"])
        esc = p["command_components"]["escape"]
        # DNp01 zeroed: population mean 0, connectome component is
        # the negative baseline arithmetic, interface unchanged kind.
        self.assertEqual(esc["population_mean"], 0.0)
        self.assertLess(esc["connectome"], 0)
        s.apply({"type": "set_gf_cut", "cut": False})
        p = s.tick(1 / 18)
        self.assertFalse(p["gf_cut"])
        self.assertGreater(
            p["command_components"]["escape"]["population_mean"], 0)

    def test_session_experiment_sync_path(self):
        s = Session(self.conn, None)
        s.apply({"type": "run_gf_experiment", "trials_per_cell": 1})
        # No running loop in tests: synchronous completion.
        self.assertEqual(s.experiment["status"], "done")
        self.assertTrue(s.experiment["result"]["summary"])


class TestSugarBitterProboscis(unittest.TestCase):
    def test_feeding_extends_bitter_suppresses(self):
        pop = {"flight": 0.02, "stop": 0.0, "escape_jump": 0.16,
               "turn_left": 0.0, "turn_right": 0.0, "walk": 0.0,
               "proboscis_extend": 0.0}
        sweet = decode_calibrated(
            pop, {"vision_center": 0.255, "taste_sweet": 1.0,
                  "feeding": 1.0}, brain_source="malecns")
        bitter = decode_calibrated(
            pop, {"vision_center": 0.255, "taste_bitter": 1.0,
                  "bitter_side": 1.0, "feeding": 0.0},
            brain_source="malecns")
        self.assertGreater(sweet["proboscis_extend"], 0.8)
        self.assertEqual(bitter["proboscis_extend"], 0.0)
        self.assertLess(bitter["turn"], 0)  # bitter right -> turn left
        comp = sweet["components"]["proboscis_extend"]
        self.assertEqual(comp["kind"],
                         "modelled_feeding_interface_not_connectome")


if __name__ == "__main__":
    unittest.main()


class TestSweepPerformanceRegression(unittest.TestCase):
    def test_full_sweep_completes_fast_with_progress(self):
        # Arc 2026-12-30: sweep stuck Running >90 s on Render.
        # Fast engine must finish 60 trials in seconds locally and
        # report progress to completion.
        import time
        seen = []
        t0 = time.time()
        result = run_giant_fiber_experiment(
            malecns(), brain_source="malecns",
            trials_per_cell=6,
            progress=lambda d, total: seen.append((d, total)))
        elapsed = time.time() - t0
        self.assertEqual(seen[-1], (60, 60))
        self.assertEqual(len(result["summary"]), 5)
        self.assertLess(elapsed, 20.0)
