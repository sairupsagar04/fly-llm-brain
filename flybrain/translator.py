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
import re
from .ollama_client import OllamaClient, keyword_modalities
from .schema import MODALITIES, SensoryReading, parse_sensory_schema

# The 8 panel sensors (playtest Fix 3): Explain must cite exactly
# these, never an invented sensor count or value.
PANEL_SENSORS = ("vision_left", "vision_center", "vision_right",
                 "odor_left", "odor_right", "looming", "ground", "light")
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10}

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


def _allowed_numbers(snapshot: dict, injection: dict | None) -> list[float]:
    """Every number an explanation may legitimately cite: snapshot
    values, their percent forms, tick, sensor count, injection."""
    vals: list[float] = [0.0, 1.0, float(len(PANEL_SENSORS))]
    def add(v):
        if isinstance(v, (int, float)):
            vals.append(float(v))
            if 0 <= v <= 1:
                vals.append(float(v) * 100)
    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        else:
            add(v)
    for section in ("sensory", "commands", "components", "counts"):
        walk(snapshot.get(section) or {})
    add(snapshot.get("tick"))
    for v in (injection or {}).values():
        add(v)
    return vals


def validate_grounded_text(text: str, snapshot: dict,
                           injection: dict | None = None) -> dict:
    """Reject LLM text citing numbers absent from the snapshot.

    Playtest defect: Explain invented 'six sensors 0.00' and scenario
    invented vision 0.80. Any numeric token must match an allowed
    value within rounding tolerance (0.011 for 0-1 scale, 1.1 for
    tick/percent scale); '<n> sensors' must be the real panel count.
    """
    allowed = _allowed_numbers(snapshot, injection)
    rejected = []
    for tok in re.findall(r"-?\d+(?:\.\d+)?", text):
        v = float(tok)
        tol = 0.011 if abs(v) <= 1.5 else 1.1
        if not any(abs(v - a) <= tol for a in allowed):
            rejected.append(tok)
    for word, n in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+sensors?\b", text, re.I) \
                and n != len(PANEL_SENSORS):
            rejected.append(f"{word} sensors")
    m = re.search(r"\b(\d+)\s+sensors?\b", text, re.I)
    if m and int(m.group(1)) != len(PANEL_SENSORS):
        rejected.append(f"{m.group(1)} sensors")
    return {"validated": not rejected, "rejected_numbers": rejected,
            "snapshot_tick": snapshot.get("tick")}


def strip_markdown(text: str) -> str:
    """Panel renders plain text; raw markdown was shown literally."""
    text = re.sub(r"[*_`#>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def snapshot_template(snapshot: dict, injection: dict | None = None) -> str:
    """Deterministic grounded fallback built only from the snapshot."""
    s = snapshot.get("sensory") or {}
    c = snapshot.get("commands") or {}
    comp = snapshot.get("components") or {}
    top = sorted(((k, s.get(k, 0.0)) for k in PANEL_SENSORS),
                 key=lambda kv: -kv[1])[:3]
    sensors = ", ".join(f"{k} {v:.2f}" for k, v in top)
    inj = ""
    if injection:
        inj = (" Scenario injection (LLM-translated, not sensed): " +
               ", ".join(f"{k} {v:.2f}" for k, v in injection.items()
                         if v > 0) + ".")
    return (f"Simulation readout (template, not LLM) at tick "
            f"{snapshot.get('tick')}: state {snapshot.get('state')}, "
            f"mode {snapshot.get('mode')}. Strongest of the "
            f"{len(PANEL_SENSORS)} sensors: {sensors}. Commands: "
            f"turn {c.get('turn', 0):.2f}, thrust "
            f"{c.get('thrust_signed', 0):.2f}, escape "
            f"{c.get('escape', 0):.2f} (connectome vs interface "
            f"split in command_components; interface term is not "
            f"biology).{inj}")


class ReadoutTranslator:
    def __init__(self, client: OllamaClient | None = None):
        self.client = client

    def translate_grounded(self, snapshot: dict, kind: str = "explain",
                           injection: dict | None = None,
                           scenario: str = ""):
        """Grounded readout -> (text, provenance, grounding dict).

        The LLM sees ONLY the exact snapshot (8 sensors, commands,
        connectome-vs-interface components, mode, tick, state) plus,
        for scenarios, the validated injection labelled as injected
        not sensed. Output citing any other number is rejected;
        one bounded retry, then the snapshot template fallback.
        """
        s = {k: round(float((snapshot.get("sensory") or {}).get(k, 0.0)), 3)
             for k in PANEL_SENSORS}
        prompt = (
            "Explain a Drosophila connectome SIMULATION readout in "
            "2-3 plain sentences, no markdown. Cite ONLY numbers "
            "given below; never invent sensor values or counts. "
            f"There are exactly {len(PANEL_SENSORS)} sensors: {s}. "
            f"Tick {snapshot.get('tick')}, state "
            f"{snapshot.get('state')}, mode {snapshot.get('mode')}. "
            f"Commands {snapshot.get('commands')}. Command "
            f"components (connectome vs hand-set interface term, "
            f"interface is not biology) {snapshot.get('components')}. "
            + (f"Scenario text: {scenario}. Validated scenario "
               f"injection (translated, NOT sensed by the fly): "
               f"{injection}. Distinguish injected from sensed. "
               if kind == "scenario" else
               "This is Explain: nothing was injected. ")
            + "State it is a simulation, not a real fly measurement.")
        if self.client is not None:
            for _attempt in range(2):
                try:
                    text = strip_markdown(
                        self.client.generate(prompt).strip())
                except Exception:
                    break
                if not text:
                    continue
                grounding = validate_grounded_text(
                    text, snapshot, injection)
                if grounding["validated"]:
                    return text, (f"{getattr(self.client, 'provider', 'ollama')}"
                                  f":{self.client.model}"), grounding
            grounding = {"validated": False,
                         "rejected_numbers": ["llm_output_rejected"],
                         "snapshot_tick": snapshot.get("tick")}
            return snapshot_template(snapshot, injection), \
                "template_fallback_not_llm", grounding
        return snapshot_template(snapshot, injection), \
            "template_fallback_not_llm", \
            {"validated": True, "rejected_numbers": [],
             "snapshot_tick": snapshot.get("tick")}

    def translate(self, scenario, modalities, motor):
        """Legacy pipeline readout; now grounding-validated too."""
        snapshot = {"tick": None, "state": "pipeline", "mode": "cli",
                    "sensory": {}, "commands": motor, "components": {}}
        if self.client is not None:
            prompt = ("A Drosophila connectome simulation was run. Scenario: "
                      + scenario + f"\nSensory activations: {modalities}\n"
                      f"Motor readout (0-1): {motor}\nIn 2-3 sentences, "
                      "describe the fly's likely behaviour. State it is a "
                      "simulation readout, not a real fly measurement. "
                      "Cite only numbers given here.")
            try:
                text = strip_markdown(self.client.generate(prompt).strip())
                if text and validate_grounded_text(
                        text, snapshot, modalities)["validated"]:
                    return text, f"{getattr(self.client, 'provider', 'ollama')}:{self.client.model}"
            except Exception:
                pass
        top = sorted(motor.items(), key=lambda kv: -kv[1])[:3]
        desc = ", ".join(f"{k}={v:.2f}" for k, v in top) or "no motor activity"
        return (f"Simulation readout (template, not LLM): strongest motor "
                f"outputs {desc}.", "template_fallback_not_llm")
