import json, tempfile, unittest
from pathlib import Path
from flybrain.connectome import load_connectome, simulate, sensory_from_modalities
from flybrain.ollama_client import parse_modalities, keyword_modalities, scenario_to_modalities
from flybrain.pipeline import run_scenario

ROOT=Path(__file__).resolve().parent.parent
def sample():
    return load_connectome(ROOT/"data/connections.csv", ROOT/"data/neurons.json",
                           source_label="SYNTHETIC SAMPLE (not FlyWire)")

class TestConnectome(unittest.TestCase):
    def test_sample_loads(self):
        c=sample(); self.assertEqual(c.n,108); self.assertGreater(c.edges,500)
        self.assertTrue(c.by_role("sensory")); self.assertTrue(c.by_role("motor"))
    def test_propagation_reaches_motor(self):
        c=sample(); s=sensory_from_modalities(c,{"vision":1.0})
        r=simulate(c,s,steps=12); motor=r.motor_readout(c)
        self.assertTrue(any(v>0.05 for v in motor.values()), motor)
        self.assertTrue(all(-1<=v<=1 for v in r.final))
    def test_no_input_no_activity(self):
        c=sample(); r=simulate(c,{},steps=5)
        self.assertTrue(all(v==0 for v in r.final))
    def test_unknown_neuron_raises(self):
        c=sample()
        with self.assertRaises(KeyError): simulate(c,{"NOPE":1.0})
    def test_unmapped_edges_skipped_not_invented(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,"n.json").write_text(json.dumps({"neurons":[
                {"id":"A","role":"sensory","modality":"vision"},
                {"id":"B","role":"motor","action":"walk"}]}))
            Path(d,"c.csv").write_text("pre,post,weight\nA,B,5\nA,GHOST,9\n")
            c=load_connectome(Path(d,"c.csv"),Path(d,"n.json"))
            self.assertEqual(c.edges,1)

class TestLLMLayer(unittest.TestCase):
    def test_parse_and_clamp(self):
        m=parse_modalities('noise {"vision":2,"olfaction":0.5} tail')
        self.assertEqual(m["vision"],1.0); self.assertEqual(m["olfaction"],0.5)
    def test_parse_garbage(self): self.assertIsNone(parse_modalities("no json"))
    def test_keyword_fallback_labelled(self):
        mods,prov=scenario_to_modalities("a looming shadow and vinegar smell",None)
        self.assertGreater(mods["vision"],0); self.assertGreater(mods["olfaction"],0)
        self.assertEqual(prov,"keyword_fallback_not_llm")
    def test_pipeline_no_llm(self):
        r=run_scenario(sample(),"sweet sugar taste",use_llm=False)
        self.assertEqual(r.modality_provenance,"keyword_fallback_not_llm")
        self.assertIn("SYNTHETIC",r.source_label); self.assertTrue(r.motor)

if __name__=="__main__": unittest.main()
