import json, tempfile, unittest
from pathlib import Path
from flybrain.ablations import run_ablation, shuffled_graph, top_pathways
from flybrain.cache import export_npz, load_connectome_cached
from flybrain.config import load_config, load_presets
from flybrain.connectome import (load_connectome, parse_sign, simulate,
                                 sensory_from_modalities, transmitter_sign)
from flybrain.model_compare import compare_models
from flybrain.pipeline import run_scenario
from flybrain.runlog import append_run_log, run_fingerprint, write_trace_csv
from flybrain.schema import parse_sensory_schema
from flybrain.translator import ReadoutTranslator, ScenarioTranslator

ROOT = Path(__file__).resolve().parent.parent
def sample():
    return load_connectome(ROOT / "data/connections.csv", ROOT / "data/neurons.json",
                           source_label="SYNTHETIC SAMPLE (not FlyWire)")

def write_case(d, neurons, csv_text):
    Path(d, "n.json").write_text(json.dumps({"neurons": neurons}))
    Path(d, "c.csv").write_text(csv_text)
    return Path(d, "c.csv"), Path(d, "n.json")

class FakeClient:
    def __init__(self, reply, model="fake:1b"):
        self.reply, self.model, self.calls = reply, model, 0
    def generate(self, prompt):
        self.calls += 1
        return self.reply(self.calls, prompt) if callable(self.reply) else self.reply

class TestSignSemantics(unittest.TestCase):
    def test_parse_and_transmitter_sign(self):
        self.assertEqual(parse_sign("inhibitory"), -1)
        self.assertEqual(parse_sign("+1"), 1)
        self.assertIsNone(parse_sign("maybe"))
        self.assertEqual(transmitter_sign("gaba"), (-1, "inhibitory"))
        self.assertEqual(transmitter_sign("acetylcholine"), (1, "excitatory"))
        self.assertEqual(transmitter_sign("dopamine"), (None, "modulatory"))
        self.assertEqual(transmitter_sign("mystery"), (None, "unknown"))

    def test_inhibitory_edge_suppresses_motor(self):
        neurons = [{"id": "A", "role": "sensory", "modality": "vision"},
                   {"id": "B", "role": "motor", "action": "walk"}]
        with tempfile.TemporaryDirectory() as d:
            csv_p, json_p = write_case(d, neurons,
                "pre,post,weight,neurotransmitter\nA,B,10,gaba\n")
            c = load_connectome(csv_p, json_p, normalize="none")
            self.assertEqual(c.signs, [-1]); self.assertLess(c.weights[0], 0)
            self.assertEqual(c.load_report["sign_counts"]["inhibitory"], 1)
            motor = simulate(c, {"A": 1.0}).motor_readout(c)
            self.assertLess(motor["walk"], 0)

    def test_explicit_sign_beats_count_and_conflict_counted(self):
        neurons = [{"id": "A", "role": "sensory", "modality": "vision",
                    "neurotransmitter": "acetylcholine"},
                   {"id": "B", "role": "motor", "action": "walk"}]
        with tempfile.TemporaryDirectory() as d:
            csv_p, json_p = write_case(d, neurons,
                "pre,post,weight,sign,neurotransmitter\nA,B,10,inhibitory,acetylcholine\n")
            c = load_connectome(csv_p, json_p, normalize="none")
            self.assertEqual(c.signs, [-1])
            self.assertGreaterEqual(c.load_report["sign_conflicts"], 1)

    def test_dale_pre_neuron_transmitter_and_mixed_sign_report(self):
        c = sample()
        self.assertIn("mixed_sign_pre_neurons", c.load_report)
        # bundled synthetic now carries explicit E/I transmitters
        self.assertEqual(c.load_report["sign_counts"]["unknown"], 0)
        self.assertGreater(c.load_report["sign_counts"]["inhibitory"], 0)
        self.assertEqual(c.load_report["mixed_sign_pre_neurons"], 0)

    def test_ei_gains_and_saturation_diagnostics(self):
        c = sample()
        s = sensory_from_modalities(c, {"vision": 1.0})
        base = simulate(c, s)
        self.assertTrue(base.diagnostics["bounded"])
        self.assertIn("saturated_fraction_history", base.diagnostics)
        self.assertEqual(len(base.diagnostics["saturated_fraction_history"]), 12)
        frozen = simulate(c, s, decay=0.99)
        self.assertLess(max(frozen.final), max(base.final))
        with self.assertRaises(ValueError):
            simulate(c, s, decay=1.0)
        with self.assertRaises(ValueError):
            simulate(c, s, inhibitory_gain=-1)

class TestCache(unittest.TestCase):
    def test_hit_miss_and_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            args = (ROOT / "data/connections.csv", ROOT / "data/neurons.json", d)
            c1, i1 = load_connectome_cached(*args, source_label="SYNTHETIC SAMPLE")
            c2, i2 = load_connectome_cached(*args, source_label="SYNTHETIC SAMPLE")
            self.assertEqual((i1["cache"], i2["cache"]), ("miss", "hit"))
            self.assertEqual(c1.weights, c2.weights)
            self.assertEqual(c1.index["S_looming_0"], c2.index["S_looming_0"])
            _c3, i3 = load_connectome_cached(*args, source_label="OTHER")
            self.assertEqual(i3["cache"], "miss")  # params are in the key

    def test_npz_export_or_honest_import_error(self):
        with tempfile.TemporaryDirectory() as d:
            try:
                out = export_npz(sample(), Path(d, "g.npz"))
                self.assertTrue(Path(out).exists())
            except ImportError:
                pass  # numpy optional; core cache does not need it

class TestAblations(unittest.TestCase):
    def test_rewire_preserves_degrees_and_is_seeded(self):
        c = sample()
        a, b = shuffled_graph(c, seed=3), shuffled_graph(c, seed=3)
        self.assertEqual(a.indices, b.indices)  # deterministic seed
        indeg = lambda g: [g.indptr[i+1]-g.indptr[i] for i in range(g.n)]
        self.assertEqual(indeg(c), indeg(a))
        outdeg = lambda g: sorted(len(x) for x in g.outgoing())
        self.assertEqual(outdeg(c), outdeg(a))
        self.assertNotEqual(c.indices, a.indices)

    def test_ablation_report_and_pathways(self):
        report = run_ablation(sample(), {"vision": 0.95}, seeds=(0, 1))
        self.assertEqual(report["baseline_top"], "escape_jump")
        self.assertIn("delta_vs_control_mean", report["summary"]["escape_jump"])
        self.assertTrue(report["pathways"]["top_edges"])
        self.assertEqual(report["pathways"]["top_motor_chain"][-1]["role"], "motor")
        json.dumps(report, default=str)

class TestSchemaAndTranslator(unittest.TestCase):
    def test_strict_schema_valid(self):
        r = parse_sensory_schema('{"sensory":[{"modality":"vision",'
                                 '"intensity":0.9,"confidence":0.8}]}')
        self.assertTrue(r.valid); self.assertEqual(r.modalities["vision"], 0.9)
        self.assertEqual(r.confidences["vision"], 0.8)

    def test_strict_schema_rejects_without_clamping(self):
        r = parse_sensory_schema('{"sensory":[{"modality":"vision",'
            '"intensity":2,"confidence":0.8},{"modality":"telepathy",'
            '"intensity":0.5,"confidence":0.5},{"modality":"olfaction",'
            '"intensity":0.5}]}')
        self.assertFalse(r.valid)
        self.assertEqual(r.modalities["vision"], 0.0)  # dropped, not clamped
        self.assertEqual(len(r.errors), 3)

    def test_legacy_form_flagged(self):
        r = parse_sensory_schema('{"vision":0.7}')
        self.assertTrue(r.legacy_form); self.assertEqual(r.modalities["vision"], 0.7)
        self.assertIsNone(r.confidences["vision"])

    def test_translator_bounded_retry_then_labelled_fallback(self):
        bad = FakeClient("no json here")
        r = ScenarioTranslator(bad, retries=1).translate("looming shadow")
        self.assertEqual(bad.calls, 2)  # bounded, never loops
        self.assertEqual(r.provenance, "keyword_fallback_not_llm")
        self.assertGreater(r.modalities["vision"], 0)
        self.assertFalse(r.valid)

    def test_llm_cannot_override_dynamics(self):
        c = sample()
        fixed = ScenarioTranslator(None)  # same sensory input both runs
        loud = ReadoutTranslator(FakeClient("The fly definitely flies to Mars."))
        quiet = ReadoutTranslator(None)
        r1 = run_scenario(c, "looming shadow", use_llm=False,
                          scenario_translator=fixed, readout_translator=loud)
        r2 = run_scenario(c, "looming shadow", use_llm=False,
                          scenario_translator=fixed, readout_translator=quiet)
        self.assertEqual(r1.motor, r2.motor)
        self.assertNotEqual(r1.interpretation, r2.interpretation)

class TestModelCompare(unittest.TestCase):
    def test_compare_fake_models_and_baseline(self):
        good = FakeClient('{"sensory":[{"modality":"vision","intensity":0.9,'
                          '"confidence":0.8}]}', model="good:3b")
        sloppy = FakeClient('{"vision":0.9}', model="sloppy:3b")
        report = compare_models({"good": good, "sloppy": sloppy,
                                 "keyword_baseline": None})
        self.assertEqual(report["models"]["good"]["schema_valid_rate"], 1.0)
        self.assertEqual(report["models"]["sloppy"]["legacy_form_rate"], 1.0)
        self.assertIn("good vs sloppy", report["pairwise_agreement"])
        json.dumps(report)

class TestPackageConfigLogs(unittest.TestCase):
    def test_config_and_presets(self):
        cfg = load_config(overrides={"seed": 5})
        self.assertEqual(cfg["seed"], 5)
        with self.assertRaises(ValueError):
            load_config(overrides={"typo_key": 1})
        presets = load_presets(ROOT / "config/presets.json")
        self.assertIn("looming_shadow", presets)
        self.assertTrue((ROOT / "pyproject.toml").exists())
        self.assertTrue((ROOT / "requirements.txt").exists())

    def test_run_log_and_trace_deterministic(self):
        c = sample()
        result, sim = run_scenario(c, "looming shadow", use_llm=False,
                                   return_sim=True)
        with tempfile.TemporaryDirectory() as d:
            log, trace = Path(d, "runs.jsonl"), Path(d, "trace.csv")
            r1 = append_run_log(log, result.to_dict(), config={"seed": 0}, seed=0)
            r2 = append_run_log(log, result.to_dict(), config={"seed": 0}, seed=0)
            self.assertEqual(r1["fingerprint"], r2["fingerprint"])
            self.assertEqual(len(log.read_text().strip().splitlines()), 2)
            write_trace_csv(trace, c, sim)
            lines = trace.read_text().strip().splitlines()
            self.assertEqual(lines[0],
                             "step,neuron_id,role,modality_or_action,value")
            self.assertGreater(len(lines), 100)
        self.assertEqual(run_fingerprint(result.to_dict()),
                         run_fingerprint(result.to_dict()))

if __name__ == "__main__":
    unittest.main()
