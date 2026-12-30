"""Phase 3: grounded Explain/scenario, no invented numbers."""
import asyncio, unittest
from flybrain.translator import (ReadoutTranslator, strip_markdown,
                                 validate_grounded_text)
from flybrain.server import Session
from flybrain.connectome import load_connectome
from pathlib import Path

SNAP = {"tick": 850, "state": "FORAGING", "mode": "connectome_rate",
        "sensory": {"vision_left": 0.0, "vision_center": 0.0,
                    "vision_right": 0.0, "odor_left": 0.07,
                    "odor_right": 0.05, "looming": 0.0,
                    "ground": 0.11, "light": 0.15},
        "commands": {"turn": -0.42, "thrust_signed": 0.3,
                     "escape": 0.0, "climb": 0.1},
        "components": {"turn": {"connectome": 0.01,
                                "interface_total": -0.43}},
        "counts": {"foods": 1, "obstacles": 0}}


class FakeClient:
    provider = "fake"; model = "fake-1"; host = "x"
    def __init__(self, replies): self.replies = list(replies); self.prompts = []
    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


class GroundingTests(unittest.TestCase):
    def test_playtest_invention_rejected(self):
        g = validate_grounded_text(
            "All six sensors were 0.00 and vision was 0.80.", SNAP)
        self.assertFalse(g["validated"])
        self.assertIn("six sensors", g["rejected_numbers"])
        self.assertIn("0.80", g["rejected_numbers"])

    def test_true_values_pass(self):
        g = validate_grounded_text(
            "At tick 850 odor_left 0.07, light 0.15, turn -0.42 "
            "across 8 sensors.", SNAP)
        self.assertTrue(g["validated"], g)

    def test_ungrounded_llm_falls_back_labelled(self):
        c = FakeClient(["vision 0.80, olfaction 0.85"] * 2)
        text, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "template_fallback_not_llm")
        self.assertFalse(g["validated"])
        self.assertIn("odor_left 0.07", text)
        self.assertIn("8 sensors", text)

    def test_grounded_llm_kept_markdown_stripped(self):
        c = FakeClient(["**Simulation:** odor_left 0.07 at tick 850."])
        text, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertTrue(g["validated"])
        self.assertNotIn("*", text)
        self.assertIn("exactly 8 sensors", c.prompts[0])

    def test_strip_markdown(self):
        self.assertEqual(strip_markdown("## **hi** `x`"), "hi x")


class ExplainNoInjectionTests(unittest.TestCase):
    def test_explain_does_not_inject_scenario_does(self):
        root = Path(__file__).resolve().parent.parent
        conn = load_connectome(str(root / "data/connections.csv"),
                               str(root / "data/neurons.json"),
                               source_label="SYNTHETIC SAMPLE")
        client = FakeClient([
            "Simulation at tick 1, odor_left 0.00.",  # explain readout
            '{"sensory": [{"modality": "olfaction", "intensity": 0.5,'
            ' "confidence": 0.9}]}',                  # scenario translate
            "Simulation, injection olfaction 0.50, tick 1."])
        s = Session(conn, client)
        s.tick(1 / 18)
        async def run():
            s.apply({"type": "explain"})
            await s._llm_task
            self.assertEqual(s.scenario_channels, {})
            self.assertEqual(s.llm["kind"], "explain")
            self.assertEqual(s.llm["sensory_injection"], {})
            rid = s.llm["request_id"]
            s.apply({"type": "run_scenario", "scenario": "banana smell"})
            await s._llm_task
            self.assertGreater(s.llm["request_id"], rid)
            self.assertTrue(s.scenario_channels)
            # pending guard dedupe: second trigger while pending no-op
            s.trigger_llm("x", kind="explain")
            first = s._llm_request_id
            s.trigger_llm("y", kind="explain")
            self.assertEqual(s._llm_request_id, first)
            await s._llm_task
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
