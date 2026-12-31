"""Dale-preserving null models, empirical p, pure/interface trials.

Critique round 2 (2026-12-31): the old shuffle permuted ``pre``
alone, leaving sign with the post slot and breaking Dale in the
control. These tests pin the corrected invariants per mode:
whole (pre, sign, transmitter) tuple permutation among same-sign
slots (sign_preserving_degree), within class-boundary+sign
(class_boundary), and magnitude permutation within sign class
(weight_only). Precomputed MaleCNS N>=200 results ship in
frontend/public/null-results.json (tools/null_models.py).
"""
import json
import unittest
from pathlib import Path

from flybrain.ablations import NULL_MODES, null_graph, shuffled_graph
from flybrain.connectome import load_connectome
from flybrain.shuffle_bench import (
    connectome_hash, degree_preserving_shuffle, empirical_p,
    pure_vs_interface_trials, run_null_one_seed, run_shuffle_bench,
    shuffle_invariants)

ROOT = Path(__file__).resolve().parent.parent


def synthetic():
    return load_connectome(
        ROOT / "data/connections.csv", ROOT / "data/neurons.json",
        source_label="SYNTHETIC SAMPLE (not FlyWire)")


def malecns():
    return load_connectome(
        ROOT / "data-malecns/connections.csv.gz.b64",
        ROOT / "data-malecns/neurons.json",
        source_label="MaleCNS v1.0 male CNS subcircuit (CC BY 4.0)")


class TestNullInvariantsSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = synthetic()

    def test_all_modes_exact_invariants(self):
        for mode in NULL_MODES:
            g = null_graph(self.conn, seed=7, mode=mode)
            inv = shuffle_invariants(self.conn, g)
            for key in ("neurons_equal", "edges_equal",
                        "in_degree_preserved", "out_degree_preserved",
                        "weight_multiset_preserved",
                        "sign_counts_preserved",
                        "transmitter_counts_preserved",
                        "tuple_multiset_preserved", "dale_preserved"):
                self.assertTrue(inv[key], f"{mode}:{key}")
            self.assertEqual(inv["duplicate_pairs"], 0, mode)
            self.assertEqual(inv["mixed_sign_pre_null"],
                             inv["mixed_sign_pre_real"], mode)
            # Sign and signed weight never disagree in the null.
            for w, s in zip(g.weights, g.signs):
                if w != 0:
                    self.assertEqual(1 if w > 0 else -1, s, mode)
            self.assertEqual(g.load_report["null_model"]["mode"], mode)

    def test_mode_specific_preservation(self):
        deg = shuffle_invariants(
            self.conn, null_graph(self.conn, 1,
                                  "sign_preserving_degree"))
        self.assertTrue(deg["per_post_weight_profile_preserved"])
        self.assertFalse(deg["topology_preserved"])
        cls_inv = shuffle_invariants(
            self.conn, null_graph(self.conn, 1, "class_boundary"))
        self.assertTrue(cls_inv["class_boundary_counts_preserved"])
        self.assertTrue(cls_inv["per_post_weight_profile_preserved"])
        w_inv = shuffle_invariants(
            self.conn, null_graph(self.conn, 1, "weight_only"))
        self.assertTrue(w_inv["topology_preserved"])
        self.assertTrue(w_inv["class_boundary_counts_preserved"])

    def test_seeded_and_legacy_aliases(self):
        a = null_graph(self.conn, seed=3, mode="sign_preserving_degree")
        b = shuffled_graph(self.conn, seed=3, mode="rewire")
        self.assertEqual(a.indices, b.indices)
        self.assertEqual(a.signs, b.signs)
        c = shuffled_graph(self.conn, seed=3, mode="shuffle_weights")
        d = null_graph(self.conn, seed=3, mode="weight_only")
        self.assertEqual(c.weights, d.weights)
        with self.assertRaises(ValueError):
            null_graph(self.conn, seed=0, mode="bogus")

    def test_degree_preserving_shuffle_mode_param(self):
        g = degree_preserving_shuffle(self.conn, seed=2,
                                      mode="class_boundary")
        self.assertIn("class_boundary", g.source_label)


class TestNullInvariantsMaleCNS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def test_malecns_one_seed_each_mode(self):
        for mode in NULL_MODES:
            g = null_graph(self.conn, seed=0, mode=mode)
            inv = shuffle_invariants(self.conn, g)
            self.assertTrue(inv["dale_preserved"], mode)
            self.assertEqual(inv["mixed_sign_pre_real"], 0, mode)
            self.assertEqual(inv["mixed_sign_pre_null"], 0, mode)
            self.assertTrue(inv["tuple_multiset_preserved"], mode)
            self.assertTrue(inv["out_degree_preserved"], mode)
            self.assertEqual(inv["duplicate_pairs"], 0, mode)
            if mode == "weight_only":
                # Topology fixed: inherits the extract's own
                # self-loops, introduces none.
                self.assertEqual(inv["self_loops"],
                                 inv["real_self_loops"])
                self.assertTrue(inv["topology_preserved"])
            else:
                self.assertEqual(inv["self_loops"], 0, mode)
                self.assertTrue(
                    inv["per_post_weight_profile_preserved"], mode)
            if mode == "class_boundary":
                self.assertTrue(
                    inv["class_boundary_counts_preserved"])


class TestStatisticsAndBench(unittest.TestCase):
    def test_empirical_p_formula(self):
        self.assertEqual(empirical_p(10.0, [1.0, 2.0, 3.0]), 0.25)
        self.assertEqual(empirical_p(0.0, [1.0, 2.0, 3.0]), 1.0)
        self.assertAlmostEqual(empirical_p(2.0, [1.0, 2.0, 3.0]),
                               0.75)

    def test_bench_structure_p_and_verdict(self):
        conn = synthetic()
        result = run_shuffle_bench(conn, brain_source="custom",
                                   seeds=4, mode="class_boundary")
        self.assertEqual(result["null_mode"], "class_boundary")
        self.assertEqual(result["connectome_hash"],
                         connectome_hash(conn))
        for name in ("odor_lateralisation", "vision_lateralisation",
                     "looming_escape_above_cruise"):
            m = result["metrics"][name]
            self.assertEqual(m["n_seeds"], 4)
            self.assertEqual(len(m["null_values"]), 4)
            self.assertGreaterEqual(m["empirical_p_one_sided"], 0.2)
            self.assertLessEqual(m["empirical_p_one_sided"], 1.0)
            self.assertIn("effect_z", m)
            self.assertIn(name, result["verdict"]["per_metric"])
        self.assertIn("empirical", result["verdict"]["criterion"])

    def test_one_seed_live_api(self):
        conn = synthetic()
        out = run_null_one_seed(conn, brain_source="custom", seed=5,
                                mode="weight_only")
        self.assertEqual(out["seed"], 5)
        self.assertEqual(out["null_mode"], "weight_only")
        self.assertTrue(out["invariants"]["dale_preserved"])
        self.assertIn("No p-value", out["note"])
        for m in out["metrics"].values():
            self.assertAlmostEqual(
                m["delta_real_minus_null"],
                m["real"] - m["null"], places=5)


class TestPureVsInterface(unittest.TestCase):
    def test_malecns_small_seeds_structure_and_direction(self):
        conn = malecns()
        out = pure_vs_interface_trials(conn, brain_source="malecns",
                                       seeds=3)
        self.assertEqual(out["seeds"], 3)
        for name, row in out["conditions"].items():
            for mode_name in ("pure", "interface"):
                self.assertEqual(row[mode_name]["trials"], 3, name)
                self.assertGreaterEqual(
                    row[mode_name]["success_rate"], 0.0)
                self.assertLessEqual(
                    row[mode_name]["success_rate"], 1.0)
            paired = row["paired"]
            self.assertEqual(sum(paired.values()), 3, name)
        # Measured direction (deterministic protocol): odor sign is
        # interface-carried, vision/looming retain pure signal.
        self.assertEqual(
            out["conditions"]["odor_right"]["pure"]["success_rate"],
            0.0)
        self.assertEqual(
            out["conditions"]["odor_right"]["interface"]
            ["success_rate"], 1.0)
        self.assertEqual(
            out["conditions"]["vision_left"]["pure"]["success_rate"],
            1.0)
        self.assertEqual(
            out["conditions"]["looming"]["pure"]["success_rate"],
            1.0)


class TestShippedNullResults(unittest.TestCase):
    def test_null_results_json_shape(self):
        path = ROOT / "frontend/public/null-results.json"
        if not path.exists():
            self.skipTest("null-results.json not generated yet; "
                          "run tools/null_models.py")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["kind"], "null_model_results")
        self.assertTrue(data["connectome_hash"])
        self.assertIn("tools/null_models.py", data["reproduce_cmd"])
        for mode in NULL_MODES:
            bench = data["null_modes"][mode]
            self.assertGreaterEqual(len(bench["seeds"]), 200, mode)
            self.assertEqual(bench["connectome_hash"],
                             data["connectome_hash"], mode)
            for name in ("odor_lateralisation",
                         "vision_lateralisation",
                         "looming_escape_above_cruise"):
                m = bench["metrics"][name]
                self.assertEqual(m["n_seeds"], len(bench["seeds"]))
                self.assertGreaterEqual(
                    m["empirical_p_one_sided"],
                    1.0 / (m["n_seeds"] + 1) - 1e-6)  # p rounded to 6dp in JSON
        pi = data["pure_vs_interface"]
        self.assertGreaterEqual(pi["seeds"], 50)
        self.assertIn("odor_left", pi["conditions"])


if __name__ == "__main__":
    unittest.main()
