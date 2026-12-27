import json, tempfile, unittest
from pathlib import Path
from flybrain.benchmarks import run_benchmarks
from flybrain.connectome import load_connectome, sensory_from_modalities, validate_connectome
from flybrain.pipeline import run_scenario
from flybrain.spiking import simulate_spiking
from flybrain.viz import viz_data, viz_html, write_viz_json

ROOT = Path(__file__).resolve().parent.parent
def sample():
    return load_connectome(ROOT / "data/connections.csv", ROOT / "data/neurons.json",
                           source_label="SYNTHETIC SAMPLE (not FlyWire)")

def write_case(d, neurons, csv_text):
    Path(d, "n.json").write_text(json.dumps({"neurons": neurons}))
    Path(d, "c.csv").write_text(csv_text)
    return Path(d, "c.csv"), Path(d, "n.json")

class TestValidation(unittest.TestCase):
    def test_sample_report_clean(self):
        c = sample(); r = c.load_report
        self.assertTrue(r["valid"], r["warnings"])
        self.assertEqual(r["rows_read"], r["edges_final"])
        self.assertEqual(r["role_counts"], {"sensory": 24, "interneuron": 60, "motor": 24})
        self.assertEqual(r["unreachable_motor_neurons"], 0)

    def test_skips_duplicates_and_bad_weights_counted(self):
        with tempfile.TemporaryDirectory() as d:
            csv_p, json_p = write_case(d, [
                {"id": "A", "role": "sensory", "modality": "vision"},
                {"id": "B", "role": "motor", "action": "walk"},
                {"id": "C", "role": "motor"}],  # no action, unreachable
                "pre,post,weight\nA,B,5\nA,B,3\nA,GHOST,9\nA,B,notanumber\nA,B,nan\n,B,1\nB,B,-2\n")
            c = load_connectome(csv_p, json_p)
            r = c.load_report
            self.assertEqual(r["skipped_unmapped_neuron"], 1)
            self.assertEqual(r["skipped_bad_weight"], 2)
            self.assertEqual(r["skipped_blank_row"], 1)
            self.assertEqual(r["duplicate_edges_merged"], 1)
            self.assertEqual(r["self_loops"], 1)
            self.assertEqual(r["negative_weights"], 1)
            self.assertFalse(r["valid"])
            self.assertTrue(any("unreachable" in w for w in r["warnings"]))
            with self.assertRaises(ValueError):
                load_connectome(csv_p, json_p, strict=True)

    def test_flywire_column_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            csv_p, json_p = write_case(d, [
                {"id": "720575940000000001", "role": "sensory", "modality": "olfaction"},
                {"id": "720575940000000002", "role": "motor", "action": "walk"}],
                "pre_root_id,post_root_id,synapse_count\n"
                "720575940000000001,720575940000000002,42\n")
            c = load_connectome(csv_p, json_p, source_label="FlyWire test fixture")
            self.assertEqual(c.edges, 1)
            self.assertEqual(c.load_report["weight_max"], 42.0)

    def test_validate_connectome_direct(self):
        self.assertTrue(validate_connectome(sample())["valid"])

class TestSpiking(unittest.TestCase):
    def test_vision_spikes_reach_motor_and_differ_from_food(self):
        c = sample()
        vision = simulate_spiking(c, sensory_from_modalities(c, {"vision": 0.95}))
        food = simulate_spiking(c, sensory_from_modalities(
            c, {"olfaction": 0.95, "gustatory": 0.95}))
        self.assertGreater(sum(vision.spike_counts), 0)
        self.assertIn(next(iter(vision.motor_readout(c))),
                      ("flight", "stop", "escape_jump"))
        self.assertIn(next(iter(food.motor_readout(c))),
                      ("proboscis_extend", "walk"))
        self.assertTrue(all(0 <= v <= 1 for v in vision.final))

    def test_spiking_silence_and_determinism(self):
        c = sample()
        self.assertEqual(sum(simulate_spiking(c, {}).spike_counts), 0)
        a = simulate_spiking(c, sensory_from_modalities(c, {"vision": 0.95}))
        b = simulate_spiking(c, sensory_from_modalities(c, {"vision": 0.95}))
        self.assertEqual(a.spike_counts, b.spike_counts)
        self.assertEqual(a.raster, b.raster)

    def test_spiking_bad_params(self):
        c = sample()
        with self.assertRaises(ValueError):
            simulate_spiking(c, {}, tau_ms=0)
        with self.assertRaises(KeyError):
            simulate_spiking(c, {"NOPE": 1.0})

    def test_pipeline_spiking_mode(self):
        r = run_scenario(sample(), "looming shadow", use_llm=False, mode="spiking")
        self.assertEqual(r.mode, "spiking"); self.assertEqual(r.steps, 60)
        self.assertGreater(max(r.motor.values()), 0)

class TestViz(unittest.TestCase):
    def test_viz_data_schema(self):
        c = sample()
        result, sim = run_scenario(c, "looming shadow", use_llm=False, return_sim=True)
        data = viz_data(c, sim, modalities=result.modalities, scenario=result.scenario)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(len(data["nodes"]), c.n)
        self.assertEqual(len(data["edge_list"]), c.edges)
        self.assertEqual(len(data["history"]), result.steps)
        self.assertIn("SYNTHETIC", data["source_label"])
        json.dumps(data)  # must be JSON-serialisable

    def test_viz_spiking_and_html_escaping(self):
        c = sample()
        result, sim = run_scenario(c, "<script>alert(1)</script> shadow",
                                   use_llm=False, mode="spiking", return_sim=True)
        data = viz_data(c, sim, scenario=result.scenario)
        self.assertIn("raster", data); self.assertIn("spike_params", data)
        page = viz_html(data)
        self.assertNotIn("<script>alert(1)</script> shadow", page)
        self.assertNotIn("http://", page); self.assertNotIn("https://", page)

    def test_write_viz_json(self):
        c = sample()
        _r, sim = run_scenario(c, "sweet sugar", use_llm=False, return_sim=True)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "viz.json")
            write_viz_json(out, c, sim)
            self.assertEqual(json.loads(out.read_text())["kind"],
                             "flybrain_visualisation")

class TestBenchmarks(unittest.TestCase):
    def test_benchmarks_all_pass_on_sample(self):
        report = run_benchmarks(sample())
        self.assertTrue(report["all_passed"],
                        [c for c in report["checks"] if not c["passed"]])
        self.assertEqual(report["passed"], report["total"])
        self.assertIn("not biological validation", report["note"])

if __name__ == "__main__":
    unittest.main()
