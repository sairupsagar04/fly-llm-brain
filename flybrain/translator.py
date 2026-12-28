"""Translator vs controller separation.

The LLM is a *translator at the periphery only*:
  ScenarioTranslator:  scenario text -> validated SensoryReading
  ReadoutTranslator:   motor readout -> human summary text
Neither can touch graph dynamics: the connectome simulation between them
is pure deterministic code, and the pipeline test proves the motor readout
is identical whatever the readout translator says. Fallbacks are
deterministic (keyword/template) and labelled ``*_not_llm`` in provenance.
"""
from __future__ import annotations
from .ollama_client import OllamaClient, keyword_modalities
from .schema import MODALITIES, SensoryReading, parse_sensory_schema

SCENARIO_PROMPT = (
    "You map an environmental scenario for a fruit fly to sensory "
    "activations. Reply with ONLY this JSON shape, no explanation:\n"
    '{"sensory": [{"modality": "<one of ' + ", ".join(MODALITIES) + '>", '
    '"intensity": <0.0-1.0>, "confidence": <0.0-1.0>}]}\n'
    "Include only modalities the scenario actually stimulates. "
    "Confidence is how sure you are that modality is present.\n"
    "Scenario: ")


class ScenarioTranslator:
    def __init__(self, client: OllamaClient | None = None, retries=1):
        self.client = client
        self.retries = max(0, retries)  # bounded: never loop on bad JSON

    def translate(self, scenario: str) -> SensoryReading:
        if self.client is not None:
            errors = []
            for _attempt in range(self.retries + 1):
                try:
                    raw = self.client.generate(
                        SCENARIO_PROMPT + scenario)
                except Exception as exc:
                    errors.append(f"{getattr(self.client, 'provider', 'llm')} unreachable: {exc.__class__.__name__}")
                    break
                reading = parse_sensory_schema(
                    raw, provenance=f"{getattr(self.client, 'provider', 'ollama')}:{self.client.model}")
                if reading.valid:
                    return reading
                errors.extend(reading.errors)
                # A partially-valid reading with real signal is kept only if
                # at least one named modality survived validation; otherwise
                # one bounded retry, then deterministic fallback.
                if any(v > 0 for v in reading.modalities.values()):
                    reading.errors = errors
                    return reading
            fallback = self._fallback(scenario)
            fallback.errors = errors + ["deterministic keyword fallback used"]
            fallback.valid = False
            return fallback
        return self._fallback(scenario)

    @staticmethod
    def _fallback(scenario: str) -> SensoryReading:
        mods = keyword_modalities(scenario)
        return SensoryReading(mods, {m: None for m in MODALITIES},
                              "keyword_fallback_not_llm")


class ReadoutTranslator:
    def __init__(self, client: OllamaClient | None = None):
        self.client = client

    def translate(self, scenario, modalities, motor):
        """Returns (text, provenance). Cannot alter the readout."""
        if self.client is not None:
            prompt = ("A Drosophila connectome simulation was run. Scenario: "
                      + scenario + f"\nSensory activations: {modalities}\n"
                      f"Motor readout (0-1): {motor}\nIn 2-3 sentences, "
                      "describe the fly's likely behaviour. State it is a "
                      "simulation readout, not a real fly measurement.")
            try:
                text = self.client.generate(prompt).strip()
                if text:
                    return text, f"{getattr(self.client, 'provider', 'ollama')}:{self.client.model}"
            except Exception:
                pass
        top = sorted(motor.items(), key=lambda kv: -kv[1])[:3]
        desc = ", ".join(f"{k}={v:.2f}" for k, v in top) or "no motor activity"
        return (f"Simulation readout (template, not LLM): strongest motor "
                f"outputs {desc}.", "template_fallback_not_llm")
