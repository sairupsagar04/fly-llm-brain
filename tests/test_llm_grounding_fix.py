"""Fix A: grounded LLM must be able to succeed; fallback diagnosable.

Regression for: Explain/scenario always template_fallback_not_llm
despite a healthy provider, identical-prompt retry, discarded
rejection reasons, and scenario answers that restated instead of
answering directionally.
"""
import asyncio
import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from flybrain import server as server_mod
from flybrain.connectome import load_connectome
from flybrain.llm_provider import InferwayClient
from flybrain.server import Session, health_payload
from flybrain.translator import (ReadoutTranslator, ScenarioTranslator,
                                 snapshot_template,
                                 validate_grounded_text)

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
    def __init__(self, replies):
        self.replies = list(replies); self.prompts = []
    def generate(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        return reply


class ValidatorHonestFormsTests(unittest.TestCase):
    def test_honest_derived_forms_pass(self):
        for text in [
            "Turn is -42%, i.e. 42% leftward; thrust 30%.",
            "The 2 strongest channels are light and ground.",
            "Odor_left is 0.07, left-right difference 0.02.",
            "Values sit in a 0.05-0.15 range at tick 850, FORAGING.",
            "Escape is 0 of 100, across eight sensors.",
        ]:
            g = validate_grounded_text(text, SNAP)
            self.assertTrue(g["validated"], (text, g))

    def test_inventions_still_rejected(self):
        for text in ["vision was 0.80", "all six sensors",
                     "running at 18 Hz", "9 sensors total",
                     "odor_left 0.93"]:
            g = validate_grounded_text(text, SNAP)
            self.assertFalse(g["validated"], (text, g))


class FeedbackRetryTests(unittest.TestCase):
    def test_retry_names_rejected_numbers_then_succeeds(self):
        c = FakeClient([
            "Simulation: vision 0.80 dominates.",
            "Simulation: the fly turns moderately left and thrusts "
            "forward with no escape; odor is weak."])
        text, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "fake:fake-1")
        self.assertTrue(g["validated"])
        self.assertIsNone(g["fallback_reason"])
        self.assertEqual(g["attempts"], 2)
        self.assertIn("0.80", c.prompts[1])
        self.assertIn("NO digits", c.prompts[1])
        self.assertNotEqual(c.prompts[0], c.prompts[1])

    def test_qualitative_first_prompt_fact_sheet(self):
        c = FakeClient(["Simulation: turning left, thrusting forward, "
                        "no escape."])
        _t, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "fake:fake-1")
        self.assertEqual(g["attempts"], 1)
        prompt = c.prompts[0]
        self.assertIn("odor_left = 0.07 (weak)", prompt)
        self.assertIn("command_turn = -0.42", prompt)
        self.assertIn("qualitative words", prompt)
        self.assertIn("exactly 8 sensors", prompt)
        # No raw nested-dict dump of components/gains.
        self.assertNotIn("{'connectome'", prompt)

    def test_double_rejection_exposes_reason_and_numbers(self):
        c = FakeClient(["vision 0.80"] * 2)
        text, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "template_fallback_not_llm")
        self.assertEqual(g["rejected_numbers"], ["0.80"])
        self.assertEqual(g["fallback_reason"], "validator_rejected:0.80")
        self.assertEqual(g["attempts"], 2)
        # Template answers directionally, not just restates.
        self.assertIn("turning moderately left", text)
        self.assertIn("forward", text)
        self.assertIn("no escape", text)

    def test_provider_error_reason_no_blind_retry(self):
        c = FakeClient([RuntimeError("inferway HTTP 503"),
                        "should not be used"])
        _t, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "template_fallback_not_llm")
        self.assertEqual(g["fallback_reason"],
                         "provider_error:inferway HTTP 503")
        self.assertEqual(g["attempts"], 1)
        self.assertEqual(len(c.prompts), 1)

    def test_empty_then_qualitative_success(self):
        c = FakeClient(["", "Simulation: turning left, no escape."])
        _t, prov, g = ReadoutTranslator(c).translate_grounded(SNAP)
        self.assertEqual(prov, "fake:fake-1")
        self.assertEqual(g["attempts"], 2)

    def test_no_client_reason(self):
        _t, prov, g = ReadoutTranslator(None).translate_grounded(SNAP)
        self.assertEqual(prov, "template_fallback_not_llm")
        self.assertEqual(g["fallback_reason"], "no_llm_client")


class ScenarioAnswerTests(unittest.TestCase):
    def test_template_olfaction_answers_directionally(self):
        text = snapshot_template(SNAP, {"olfaction": 0.7},
                                 kind="scenario",
                                 scenario="banana smell ahead?")
        self.assertIn("pushes toward approach", text)
        self.assertIn("both antennae", text)
        self.assertIn("not sensed", text)
        self.assertIn("turning moderately left", text)  # current motion

    def test_template_vision_and_unwired_and_empty(self):
        vision = snapshot_template(SNAP, {"vision": 0.9},
                                   kind="scenario")
        self.assertIn("avoidance and escape", vision)
        thermo = snapshot_template(SNAP, {"thermosensory": 0.9},
                                   kind="scenario")
        self.assertIn("no wired", thermo)
        empty = snapshot_template(SNAP, {}, kind="scenario")
        self.assertIn("nothing new pushes", empty)
        self.assertIn("turning moderately left", empty)

    def test_scenario_prompt_carries_question_and_injection(self):
        c = FakeClient(["Simulation: injected odor pushes the fly to "
                        "approach forward, bending its current left "
                        "turn; nothing is escaping."])
        _t, prov, g = ReadoutTranslator(c).translate_grounded(
            SNAP, kind="scenario", injection={"olfaction": 0.7},
            scenario="what if banana smell drifts in?")
        self.assertEqual(prov, "fake:fake-1")
        self.assertIn("what if banana smell", c.prompts[0])
        self.assertIn("injected_olfaction = 0.70", c.prompts[0])
        self.assertIn("NOT sensed", c.prompts[0])


class ScenarioTranslatorRetryTests(unittest.TestCase):
    def test_feedback_retry_after_bad_json(self):
        c = FakeClient([
            "I think it smells bananas",
            '{"sensory": [{"modality": "olfaction", "intensity": 0.6,'
            ' "confidence": 0.9}]}'])
        reading = ScenarioTranslator(c).translate("banana smell")
        self.assertTrue(reading.valid)
        self.assertGreater(reading.modalities["olfaction"], 0)
        self.assertIn("previous reply was rejected", c.prompts[1])

    def test_provider_error_retried_once(self):
        c = FakeClient([
            RuntimeError("inferway HTTP 503"),
            '{"sensory": [{"modality": "vision", "intensity": 0.5,'
            ' "confidence": 0.8}]}'])
        reading = ScenarioTranslator(c).translate("looming shadow")
        self.assertTrue(reading.valid)
        self.assertEqual(len(c.prompts), 2)


class FakeResponse(io.BytesIO):
    status = 200
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def _urlopen_factory(captured, payloads):
    def fake(req, timeout=None):
        captured.append(req)
        body = payloads.pop(0)
        if isinstance(body, Exception):
            raise body
        return FakeResponse(json.dumps(body).encode())
    return fake


class InferwayShapeTests(unittest.TestCase):
    def test_list_parts_content_and_max_tokens(self):
        captured = []
        payload = {"choices": [{"finish_reason": "stop", "message": {
            "content": [{"type": "text", "text": "turning "},
                        {"type": "text", "text": "left"}]}}]}
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   _urlopen_factory(captured, [payload])):
            out = InferwayClient("dummy").generate("x", max_tokens=99)
        self.assertEqual(out, "turning left")
        self.assertEqual(json.loads(captured[0].data)["max_tokens"], 99)

    def test_null_content_length_is_labelled_not_swallowed(self):
        payload = {"choices": [{"finish_reason": "length", "message": {
            "content": None, "reasoning_content": "secret thoughts 0.99"}}]}
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   _urlopen_factory([], [payload])):
            with self.assertRaises(RuntimeError) as ctx:
                InferwayClient("dummy").generate("x")
        self.assertIn("empty content", str(ctx.exception))
        self.assertIn("finish_reason=length", str(ctx.exception))
        self.assertNotIn("secret", str(ctx.exception))

    def test_no_blind_internal_retry_by_default(self):
        err = urllib.error.HTTPError(
            "https://api.inferway.ai/v1/chat/completions", 503,
            "Unavailable", {}, None)
        captured = []
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   _urlopen_factory(captured, [err])):
            with self.assertRaises(RuntimeError):
                InferwayClient("dummy").generate("x")
        self.assertEqual(len(captured), 1)


class PayloadAndHealthReasonTests(unittest.TestCase):
    def _session(self, client):
        root = Path(__file__).resolve().parent.parent
        conn = load_connectome(str(root / "data/connections.csv"),
                               str(root / "data/neurons.json"),
                               source_label="SYNTHETIC SAMPLE")
        return conn, Session(conn, client)

    def test_session_payload_and_health_expose_reason(self):
        conn, s = self._session(
            FakeClient(["vision 0.87 across 42 sensors"] * 2))
        s.tick(1 / 18)
        async def run():
            s.apply({"type": "explain"})
            await s._llm_task
        asyncio.run(run())
        self.assertEqual(s.llm["provenance"].split(" / ")[-1],
                         "template_fallback_not_llm")
        self.assertTrue(
            s.llm["fallback_reason"].startswith("validator_rejected:"),
            s.llm["fallback_reason"])
        self.assertEqual(s.llm["grounding"]["fallback_reason"],
                         s.llm["fallback_reason"])
        health = health_payload(conn, s.client, True)
        self.assertEqual(health["llm"]["last_fallback_reason"],
                         s.llm["fallback_reason"])
        self.assertIsNotNone(health["llm"]["last_fallback_at_unix"])
        # Explicit override (pure-function path) also works.
        health2 = health_payload(
            conn, None, False,
            llm_last_fallback={"reason": "no_llm_client",
                               "at_unix": 123})
        self.assertEqual(health2["llm"]["last_fallback_reason"],
                         "no_llm_client")


if __name__ == "__main__":
    unittest.main()
