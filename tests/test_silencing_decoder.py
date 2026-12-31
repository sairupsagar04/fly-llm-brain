"""True GF silencing, DNa01/DNa02 decoder candidates, LC10a audit.

Critique round 2 (2026-12-31):
- Experiment gf_cut must clamp DNp01 in propagation
  (silenced_ids), not merely zero its decoder readout pool.
- DNa02 R-L is the primary LC10a-pursuit readout candidate,
  DNa01 the control; opt-in only, composite stays default.
- LC10a/AOTU019/AOTU025/DNa paths exist in the extract with the
  ipsilateral-excitatory + contralateral-inhibitory structure.
"""
import unittest
from pathlib import Path

from flybrain.brains import resolve_brain
from flybrain.connectome import (load_connectome,
                                 sensory_from_channels)
from flybrain.decoder import (DNA_CANDIDATE_CALIBRATION,
                              decode_calibrated)
from flybrain.experiment import (gf_neuron_ids, lc10_path_audit,
                                 run_giant_fiber_experiment,
                                 run_lc10_chase_trials)
from flybrain.fast import simulate_fast
from flybrain.neuron_tools import neuron_tools_info

ROOT = Path(__file__).resolve().parent.parent
POP = {"turn_right": 0.01, "turn_left": 0.02, "flight": 0.03,
       "stop": 0.01, "escape_jump": 0.2, "walk": 0.01}


def malecns():
    spec = resolve_brain("malecns")
    return load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"])


class TestTrueSilencing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def test_silenced_neuron_clamped_and_downstream_changes(self):
        conn = self.conn
        gf = gf_neuron_ids(conn)
        self.assertEqual(len(gf), 2)
        sensory = sensory_from_channels(
            conn, {"vision_center": 0.255, "looming": 1.0})
        intact = simulate_fast(conn, sensory, steps=32)
        silenced = simulate_fast(conn, sensory, steps=32,
                                 silenced_ids=gf)
        for nid in gf:
            i = conn.index[nid]
            self.assertGreater(intact.final[i], 0.1)
            self.assertEqual(silenced.final[i], 0.0)
            # Every history step clamped, not just the readout.
            self.assertTrue(all(h[i] == 0.0
                                for h in silenced.history))
        self.assertEqual(silenced.params["silenced_ids"], gf)
        # Downstream propagation differs somewhere beyond DNp01
        # itself -- readout-zeroing would leave the whole vector
        # identical, true silencing does not.
        gf_idx = {conn.index[nid] for nid in gf}
        downstream_diff = max(
            abs(intact.final[i] - silenced.final[i])
            for i in range(conn.n) if i not in gf_idx)
        self.assertGreater(downstream_diff, 1e-4)

    def test_experiment_gf_cut_is_true_silencing(self):
        result = run_giant_fiber_experiment(
            self.conn, "malecns", ramp_ticks=(2,),
            trials_per_cell=2)
        self.assertEqual(
            result["ablation"]["kind"],
            "true_silencing_clamp_in_propagation")
        self.assertEqual(result["ablation"]["silenced_ids"],
                         gf_neuron_ids(self.conn))
        for trial in result["trials"]:
            if trial["condition"] == "gf_cut":
                self.assertEqual(
                    trial["ablation_kind"],
                    "true_silencing_clamp_in_propagation")
            else:
                self.assertEqual(trial["ablation_kind"], "none")
        row = result["summary"][0]
        self.assertLess(
            row["delta"]["peak_escape_connectome_cut_minus_intact"],
            0)
        self.assertEqual(
            row["delta"]["peak_escape_interface_cut_minus_intact"],
            0.0)

    def test_neuron_tools_docs_distinguish_cuts(self):
        info = neuron_tools_info()
        self.assertIn("true", info["silence"].lower())
        self.assertIn("readout-zeroing", info["silence"])


class TestDnaDecoderCandidates(unittest.TestCase):
    def test_default_composite_unchanged(self):
        d = decode_calibrated(POP, {}, brain_source="malecns",
                              population_by_side={
                                  "walk:left": 0.01,
                                  "walk:right": 0.02,
                                  "escape_jump:left": 0.15,
                                  "escape_jump:right": 0.14})
        self.assertEqual(
            d["components"]["turn"]["readout"],
            "malecns_evoked_composite_dna_walk_escape_side")

    def test_dna02_readout_math_and_label(self):
        named = {"DNa02:left": 0.08421, "DNa02:right": -0.00051}
        d = decode_calibrated(
            POP, {}, brain_source="malecns", pure_connectome=True,
            turn_readout="dna02", named_populations=named)
        expected = DNA_CANDIDATE_CALIBRATION["gain"] * (
            (-0.00051 - 0.08421)
            - DNA_CANDIDATE_CALIBRATION[
                "baseline_right_minus_left"]["rate"]["DNa02"])
        self.assertAlmostEqual(d["turn"], expected, places=9)
        self.assertLess(d["turn"], -0.3)  # left dot -> turn left
        self.assertEqual(d["components"]["turn"]["readout"],
                         "single_type_DNa02_right_minus_left")
        self.assertEqual(d["components"]["turn"]["interface_total"],
                         0.0)

    def test_missing_named_populations_raise_no_silent_fallback(self):
        with self.assertRaises(ValueError):
            decode_calibrated(POP, {}, turn_readout="dna01")
        with self.assertRaises(ValueError):
            decode_calibrated(POP, {}, turn_readout="bogus",
                              named_populations={})


class TestLc10AuditAndChase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()
        cls.audit = lc10_path_audit(cls.conn)

    def test_pools_present(self):
        pools = self.audit["pools"]
        self.assertEqual(pools["LC10a"]["total"], 56)
        self.assertEqual(pools["AOTU019"]["total"], 2)
        self.assertEqual(pools["AOTU025"]["total"], 2)
        self.assertEqual(pools["DNa01"]["total"], 2)
        self.assertEqual(pools["DNa02"]["total"], 2)
        self.assertEqual(pools["AOTU019"]["transmitters"], ["gaba"])
        # LC10a is interneuron, essentially not sensory-driven in
        # this extract: chase stimulus must inject it directly.
        self.assertEqual(pools["LC10a"]["roles"], ["interneuron"])
        self.assertLessEqual(
            self.audit["lc10a_inputs"]["sensory_inputs"], 1)

    def test_path_structure_ipsi_excitatory_contra_inhibitory(self):
        blocks = self.audit["direct_blocks"]
        aotu025 = blocks["LC10a->AOTU025"]
        self.assertTrue(all("left->AOTU025:left" in k
                            or "right->AOTU025:right" in k
                            for k in aotu025))
        self.assertGreater(
            sum(a["sum_weight"] for a in aotu025.values()), 1.0)
        # AOTU025 -> DNa02 ipsilateral only, no AOTU025->DNa01.
        self.assertIn("AOTU025->DNa02", blocks)
        self.assertNotIn("AOTU025->DNa01", blocks)
        # AOTU019 (GABA) -> DNa contralateral, stronger to DNa02.
        to_dna02 = sum(a["sum_weight"] for a in
                       blocks["AOTU019->DNa02"].values())
        to_dna01 = sum(a["sum_weight"] for a in
                       blocks["AOTU019->DNa01"].values())
        self.assertLess(to_dna02, to_dna01)  # more negative
        self.assertLess(to_dna02, -0.03)
        # No direct LC10a -> DNa edges; two-hop strongly DNa02.
        self.assertNotIn("LC10a->DNa01", blocks)
        self.assertNotIn("LC10a->DNa02", blocks)
        self.assertGreater(
            self.audit["two_hop"]["LC10a->*->DNa02"]["paths"],
            5 * self.audit["two_hop"]["LC10a->*->DNa01"]["paths"])

    def test_chase_held_out_small_seeds_dna02_beats_dna01(self):
        out = run_lc10_chase_trials(self.conn, "malecns", seeds=3)
        self.assertTrue(out["held_out"])
        self.assertGreater(
            out["readouts"]["dna02"]["lateralisation"],
            out["readouts"]["dna01"]["lateralisation"])
        self.assertEqual(
            out["readouts"]["dna02"]["sign_accuracy"], 1.0)
        self.assertTrue(
            out["decision"]["adopt_dna02_opt_in_pursuit_readout"])
        self.assertFalse(out["decision"]["switch_default_readout"])


if __name__ == "__main__":
    unittest.main()
