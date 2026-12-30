"""Provider selection / Inferway client tests. Mocked HTTP only:
no real key, no real Inferway call, key never in output."""
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from flybrain.llm_provider import (INFERWAY_DEFAULT_MODEL, InferwayClient,
                                   make_llm_client)
from flybrain.translator import ScenarioTranslator

DUMMY = "dummy-key-not-real"


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_urlopen_factory(captured, payloads):
    def fake(req, timeout=None):
        captured.append(req)
        body = payloads.pop(0)
        if isinstance(body, Exception):
            raise body
        return FakeResponse(json.dumps(body).encode())
    return fake


class SelectionTests(unittest.TestCase):
    def test_default_is_local_ollama(self):
        client, name = make_llm_client(environ={})
        self.assertEqual(name, "ollama")
        self.assertEqual(client.provider, "ollama")
        self.assertEqual(client.model, "qwen2.5-coder:3b")

    def test_inferway_without_key_is_connectome_only(self):
        client, name = make_llm_client(environ={"LLM_PROVIDER": "inferway"})
        self.assertIsNone(client)
        self.assertEqual(name, "inferway")

    def test_inferway_with_key_uses_free_default_model(self):
        client, name = make_llm_client(environ={
            "LLM_PROVIDER": "inferway", "INFERWAY_API_KEY": DUMMY})
        self.assertEqual(name, "inferway")
        self.assertEqual(client.model, INFERWAY_DEFAULT_MODEL)
        self.assertEqual(client.host, "https://api.inferway.ai/v1")

    def test_none_provider(self):
        client, name = make_llm_client(environ={"LLM_PROVIDER": "none"})
        self.assertIsNone(client)
        self.assertEqual(name, "none")


class InferwayClientTests(unittest.TestCase):
    def test_generate_posts_chat_and_parses_content(self):
        captured = []
        payload = {"choices": [{"message": {"content":
                   '{"sensory": [{"modality": "olfaction",'
                   ' "intensity": 0.8, "confidence": 0.9}]}'}}]}
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory(captured, [payload])):
            client = InferwayClient(DUMMY)
            out = client.generate("vinegar smell")
        self.assertIn("olfaction", out)
        req = captured[0]
        self.assertTrue(req.full_url.endswith("/chat/completions"))
        sent = json.loads(req.data)
        self.assertEqual(sent["model"], INFERWAY_DEFAULT_MODEL)
        # Key travels only in the auth header, never in the body.
        self.assertNotIn(DUMMY, req.data.decode())

    def test_translator_provenance_names_inferway(self):
        captured = []
        payload = {"choices": [{"message": {"content":
                   '{"sensory": [{"modality": "vision",'
                   ' "intensity": 0.7, "confidence": 0.8}]}'}}]}
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory(captured, [payload])):
            reading = ScenarioTranslator(InferwayClient(DUMMY)).translate(
                "looming shadow")
        self.assertTrue(reading.provenance.startswith("inferway:"))
        self.assertGreater(reading.modalities["vision"], 0)

    def test_auth_failure_falls_back_labelled_without_key_leak(self):
        err = urllib.error.HTTPError(
            "https://api.inferway.ai/v1/chat/completions", 401,
            "Unauthorized", {}, None)
        captured = []
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory(captured, [err])):
            reading = ScenarioTranslator(InferwayClient(DUMMY)).translate(
                "vinegar smell drifts in")
        self.assertEqual(reading.provenance, "keyword_fallback_not_llm")
        self.assertNotIn(DUMMY, " ".join(reading.errors))

    def test_available_false_for_dummy_key(self):
        err = urllib.error.HTTPError(
            "https://api.inferway.ai/v1/models", 401,
            "Unauthorized", {}, None)
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory([], [err])):
            self.assertFalse(InferwayClient(DUMMY).available())

    def test_available_true_when_model_listed(self):
        payload = {"data": [{"id": INFERWAY_DEFAULT_MODEL}]}
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory([], [payload])):
            self.assertTrue(InferwayClient(DUMMY).available())

    def test_bounded_retry_on_503_then_success(self):
        err = urllib.error.HTTPError(
            "https://api.inferway.ai/v1/chat/completions", 503,
            "Unavailable", {}, None)
        payload = {"choices": [{"message": {"content": "ok"}}]}
        captured = []
        with patch("flybrain.llm_provider.urllib.request.urlopen",
                   fake_urlopen_factory(captured, [err, payload])), \
             patch("flybrain.llm_provider.time.sleep", lambda s: None):
            # Internal blind retry is opt-in now (fix A): translators
            # own the retry budget and retry with feedback instead.
            self.assertEqual(
                InferwayClient(DUMMY, retries=1).generate("x"), "ok")
        self.assertEqual(len(captured), 2)


if __name__ == "__main__":
    unittest.main()
