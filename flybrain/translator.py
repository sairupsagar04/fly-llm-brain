"""Translator vs controller separation.

The LLM is a *translator at the periphery only*:
  ScenarioTranslator:  scenario text -> validated SensoryReading
  ReadoutTranslator:   motor readout -> human summary text
Neither can touch graph dynamics: the connectome simulation between them
is pure deterministic code, and the pipeline test proves the motor readout
is identical whatever the readout translator says. Fallbacks are
deterministic (keyword/template) and labelled ``*_not_llm`` in provenance.

Grounding design (fix A, 2026-12-30): Explain/scenario used to *always*
fall back to the template despite a healthy provider. Root causes were
(1) the prompt dumped raw nested dicts (full-precision components incl.
gains/baselines) and invited numeric citation, so the model cited
derived/rounded/percent/range numbers the validator rejected;
(2) the single retry resent the *identical* prompt at temperature 0.2,
reproducing the same rejected text; (3) the actual rejected numbers and
provider errors were discarded, so the failure was undiagnosable.
Now: the prompt is a flat fact sheet with precomputed qualitative
direction/band words and instructs qualitative-first (numbers optional,
copy-exact if used); the validator additionally accepts honest derived
forms (signed/abs percents, 1-decimal roundings, ranges, small
enumeration integers, same-section pairwise differences); the one retry
carries feedback naming the rejected numbers and demands a no-digits
rewrite; and every outcome exposes ``fallback_reason``.
"""
from __future__ import annotations
import inspect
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
    "activations. Reply with ONLY this JSON shape, no explanation, "
    "no markdown fences:\n"
    '{"sensory": [{"modality": "<one of ' + ", ".join(MODALITIES) + '>", '
    '"intensity": <0.0-1.0>, "confidence": <0.0-1.0>}]}\n'
    "Include only modalities the scenario actually stimulates. "
    "Confidence is how sure you are that modality is present.\n"
    "Scenario: ")


def _generate(client, prompt: str, max_tokens: int) -> str:
    """Call client.generate, passing max_tokens only if supported.

    InferwayClient accepts it (caps runaway/verbose replies, a latency
    and invented-numbers source); OllamaClient and test fakes take the
    prompt only. Non-string content (None/list parts from some
    OpenAI-compatible lanes) is normalised by the provider, but guard
    here too so a shape surprise becomes a labelled fallback, never a
    crash swallowed as a mystery rejection.
    """
    try:
        params = inspect.signature(client.generate).parameters
    except (TypeError, ValueError):
        params = {}
    if "max_tokens" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in params.values()):
        out = client.generate(prompt, max_tokens=max_tokens)
    else:
        out = client.generate(prompt)
    if out is None:
        raise RuntimeError("provider returned empty content")
    if not isinstance(out, str):
        out = str(out)
    return out


def _provider_error_reason(exc: Exception) -> str:
    """Stable, secret-free fallback_reason for a provider failure.

    Only our own RuntimeError messages (HTTP code / class name, built
    in llm_provider without headers or keys) are surfaced; anything
    else is reduced to its class name so URLs/keys can never leak.
    """
    if isinstance(exc, RuntimeError) and str(exc):
        detail = re.sub(r"\s+", " ", str(exc))[:120]
        return f"provider_error:{detail}"
    return f"provider_error:{exc.__class__.__name__}"


class ScenarioTranslator:
    def __init__(self, client: OllamaClient | None = None, retries=1):
        self.client = client
        self.retries = max(0, retries)  # bounded: never loop on bad JSON

    def translate(self, scenario: str) -> SensoryReading:
        if self.client is not None:
            errors = []
            prompt = SCENARIO_PROMPT + scenario
            for _attempt in range(self.retries + 1):
                try:
                    raw = _generate(self.client, prompt, max_tokens=220)
                except Exception as exc:
                    # Transient provider errors (429/5xx/timeout) get
                    # the same one bounded retry as bad JSON; the old
                    # code broke immediately, wasting the retry budget.
                    errors.append(
                        f"{getattr(self.client, 'provider', 'llm')} "
                        f"unreachable: {_provider_error_reason(exc)}")
                    continue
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
                # Feedback retry: name what was wrong instead of
                # resending the identical prompt (which reproduced
                # the identical bad output at low temperature).
                prompt = (SCENARIO_PROMPT + scenario +
                          "\nYour previous reply was rejected: " +
                          "; ".join(reading.errors[:3]) +
                          ". Reply with ONLY the JSON object.")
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
    """Every number an explanation may legitimately cite.

    Snapshot/injection values, their percent forms (signed and
    absolute -- "turn -42%" / "42% leftward" are both honest readings
    of turn=-0.42), 2-decimal copy-exact roundings, tick,
    object counts, the panel sensor count, small enumeration integers
    ("the 2 strongest channels"), 100 (percent scale), and pairwise
    differences within the sensory and within the commands section
    (odor_left minus odor_right is a real derived quantity; the prompt
    still tells the model not to compute, this only stops honest
    arithmetic from being rejected). Invented sensor values such as
    vision 0.80 when nothing is near it stay rejected.
    """
    # 0/1 scale anchors, panel count, percent scale, enumerations.
    vals: list[float] = [0.0, 1.0, float(len(PANEL_SENSORS)), 100.0]
    vals += [float(i) for i in range(len(PANEL_SENSORS) + 1)]

    def add(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            vals.append(float(v))
            if -1 <= v <= 1:
                vals.append(float(v) * 100)        # signed percent
                vals.append(abs(float(v)) * 100)   # absolute percent
                # 2-decimal copy-exact form only: a 1-decimal
                # allowance let invented 0.80 pass as "rounding" of
                # light=0.85. Coarse claims should be qualitative.
                vals.append(round(float(v), 2))

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        else:
            add(v)

    for section in ("sensory", "commands", "counts"):
        walk(snapshot.get(section) or {})
    # Components: only the connectome/interface split the fact sheet
    # actually shows -- not audit internals (gains, baselines,
    # population means, pre-clamp totals), whose dense values made
    # almost any invented decimal "match" something.
    for part in (snapshot.get("components") or {}).values():
        if isinstance(part, dict):
            for key in ("connectome", "interface_total"):
                if key in part:
                    add(part[key])
    add(snapshot.get("tick"))
    for v in (injection or {}).values():
        add(v)
    # Same-section pairwise differences (derived, honest).
    for section in ("sensory", "commands"):
        nums = [float(v) for v in (snapshot.get(section) or {}).values()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)]
        for a in nums:
            for b in nums:
                vals.append(a - b)
    return vals


# A leading minus counts only when it is not glued to a preceding
# digit/dot, so a range "2-3" / "0.2-0.3" tokenises as two positive
# endpoints instead of "2" and "-3" (the old regex rejected ranges).
_NUMBER_RE = re.compile(
    r"(?<![\d.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def validate_grounded_text(text: str, snapshot: dict,
                           injection: dict | None = None) -> dict:
    """Reject LLM text citing numbers absent from the snapshot.

    Playtest defect: Explain invented 'six sensors 0.00' and scenario
    invented vision 0.80 -- those stay rejected, as does any
    '<n> sensors' other than the real panel count. Honest forms
    (tick, state/mode words are text, percents, roundings, ranges,
    enumerations, same-section differences) pass; see
    _allowed_numbers. Tolerance: 0.011 on the 0-1 scale, 1.1 on the
    tick/percent scale.
    """
    allowed = _allowed_numbers(snapshot, injection)
    rejected = []
    for tok in _NUMBER_RE.findall(text):
        try:
            v = float(tok)
        except ValueError:
            rejected.append(tok)
            continue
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
    # Dedupe, keep order: feedback/reason strings stay short.
    rejected = list(dict.fromkeys(rejected))
    return {"validated": not rejected, "rejected_numbers": rejected,
            "snapshot_tick": snapshot.get("tick"),
            "fallback_reason": None, "attempts": 0}


def strip_markdown(text: str) -> str:
    """Panel renders plain text; raw markdown was shown literally."""
    text = re.sub(r"[*_`#>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ---- qualitative direction/band words (shared by prompt + template) --
# Sign conventions (decoder.py): turn -1 left .. +1 right;
# thrust_signed + forward; escape 0..1; climb + up.

def _band(v: float) -> str:
    a = abs(v)
    return ("absent" if a < 0.02 else "weak" if a < 0.2
            else "moderate" if a < 0.5 else "strong")


def _turn_phrase(turn: float) -> str:
    if turn < -0.05:
        return f"turning {_band(turn)}ly left".replace("weakly", "slightly")
    if turn > 0.05:
        return f"turning {_band(turn)}ly right".replace("weakly", "slightly")
    return "holding a roughly straight heading"


def _thrust_phrase(thrust: float) -> str:
    if thrust > 0.05:
        return f"thrusting {_band(thrust)}ly forward".replace(
            "weakly", "gently")
    if thrust < -0.05:
        return "thrusting backward"
    return "with little forward thrust"


def _escape_phrase(escape: float) -> str:
    if escape > 0.3:
        return "with a strong escape response"
    if escape > 0.05:
        return "with a mild escape urge"
    return "with no escape response"


def _side_phrase(left: float, right: float, noun: str) -> str:
    if left - right > 0.02:
        return f"{noun} stronger on the left"
    if right - left > 0.02:
        return f"{noun} stronger on the right"
    return f"{noun} roughly balanced left/right"


# What each injected modality pushes toward once it rides the next
# ticks (server maps vision->vision_center+looming, olfaction->both
# antennae symmetrically, gustatory/mechanosensory->their channels;
# thermosensory/hygrosensory have no wired channel in this sim).
_INJECTION_PUSH = {
    "olfaction": "approach to the odor source (forward flight); "
                 "it is injected equally to both antennae, so it "
                 "adds no left/right bias by itself",
    "vision": "visual avoidance and escape (it also drives the "
              "looming channel), turning away rather than approaching",
    "mechanosensory": "escape/away movement from the disturbance",
    "gustatory": "feeding/approach behaviour toward the taste source",
    "thermosensory": "no direct push -- this simulation has no wired "
                     "thermosensory channel, so the injection is "
                     "labelled but does not steer the fly",
    "hygrosensory": "no direct push -- this simulation has no wired "
                    "hygrosensory channel, so the injection is "
                    "labelled but does not steer the fly",
}


def _directional_answer(snapshot: dict, injection: dict | None,
                        kind: str) -> str:
    """First-sentence answer derived from the data, not a restatement.

    Explain: what the fly is doing now (turn/thrust/escape words from
    the commands). Scenario: what the dominant injected channel will
    push toward, plus the current heading it acts on -- the snapshot
    commands predate the injection, which rides subsequent ticks.
    """
    c = snapshot.get("commands") or {}
    now = (f"{_turn_phrase(float(c.get('turn', 0.0)))}, "
           f"{_thrust_phrase(float(c.get('thrust_signed', 0.0)))}, "
           f"{_escape_phrase(float(c.get('escape', 0.0)))}")
    active = {k: float(v) for k, v in (injection or {}).items()
              if isinstance(v, (int, float)) and v > 0}
    if kind != "scenario":
        return f"The simulated fly is {now}."
    if not active:
        return ("No sensory channel was injected for this scenario, "
                f"so nothing new pushes the fly; it continues {now}.")
    dominant = max(active, key=active.get)
    push = _INJECTION_PUSH.get(
        dominant, "a response in that modality (no directional "
                  "mapping is wired for it in this simulation)")
    others = [k for k in active if k != dominant]
    extra = (f" Secondary injected: {', '.join(sorted(others))}."
             if others else "")
    return (f"The injected {dominant} (translated from the scenario, "
            f"not sensed) pushes toward {push}.{extra} The snapshot "
            f"commands predate that injection; right now the fly is "
            f"{now}, so expect the push to bend that motion over the "
            f"next ticks rather than an instant flip.")


def snapshot_template(snapshot: dict, injection: dict | None = None,
                      kind: str = "explain",
                      scenario: str = "") -> str:
    """Deterministic grounded fallback built only from the snapshot.

    Answers directionally first (see _directional_answer), then cites
    the exact snapshot values. Used when there is no LLM client or the
    LLM output was rejected/unavailable; always labelled not-LLM.
    """
    s = snapshot.get("sensory") or {}
    c = snapshot.get("commands") or {}
    top = sorted(((k, float(s.get(k, 0.0))) for k in PANEL_SENSORS),
                 key=lambda kv: -kv[1])[:3]
    sensors = ", ".join(f"{k} {v:.2f}" for k, v in top)
    inj = ""
    if injection:
        inj = (" Scenario injection (translated, not sensed): " +
               ", ".join(f"{k} {v:.2f}" for k, v in injection.items()
                         if isinstance(v, (int, float)) and v > 0) + ".")
    return (f"{_directional_answer(snapshot, injection, kind)} "
            f"Simulation readout (template, not LLM) at tick "
            f"{snapshot.get('tick')}: state {snapshot.get('state')}, "
            f"mode {snapshot.get('mode')}. Strongest of the "
            f"{len(PANEL_SENSORS)} sensors: {sensors}; "
            f"{_side_phrase(float(s.get('odor_left', 0.0)), float(s.get('odor_right', 0.0)), 'odor')}, "
            f"{_side_phrase(float(s.get('vision_left', 0.0)), float(s.get('vision_right', 0.0)), 'vision')}. "
            f"Commands: turn {float(c.get('turn', 0.0)):.2f}, thrust "
            f"{float(c.get('thrust_signed', 0.0)):.2f}, escape "
            f"{float(c.get('escape', 0.0)):.2f} (connectome vs interface "
            f"split in command_components; interface term is not "
            f"biology).{inj}")


def _fact_sheet(snapshot: dict, injection: dict | None,
                kind: str, scenario: str) -> str:
    """Flat, copy-friendly facts + precomputed qualitative words.

    The old prompt dumped nested dicts at full precision (components
    included gains/baselines); models then cited derived numbers the
    validator rejected. Here every citable number is pre-rounded on
    its own ``key = value`` line and the direction/band conclusions
    are already drawn, so a purely qualitative answer is easy.
    """
    s = {k: float((snapshot.get("sensory") or {}).get(k, 0.0))
         for k in PANEL_SENSORS}
    c = snapshot.get("commands") or {}
    comp = snapshot.get("components") or {}
    lines = [f"tick = {snapshot.get('tick')}",
             f"state = {snapshot.get('state')}",
             f"mode = {snapshot.get('mode')}",
             f"sensor_count = {len(PANEL_SENSORS)}"]
    lines += [f"{k} = {v:.2f} ({_band(v)})" for k, v in s.items()]
    for k, v in (snapshot.get("counts") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            lines.append(f"count_{k} = {v}")
    for key in ("turn", "thrust_signed", "escape", "climb"):
        if key in c:
            lines.append(f"command_{key} = {float(c[key]):.2f}")
    for key in ("turn", "escape", "thrust"):
        part = comp.get(key) or {}
        if "connectome" in part and "interface_total" in part:
            conn_v = float(part["connectome"])
            iface_v = float(part["interface_total"])
            who = ("interface term larger" if abs(iface_v) > abs(conn_v)
                   else "connectome term larger")
            lines.append(
                f"{key}_split: connectome = {conn_v:.2f}, "
                f"interface = {iface_v:.2f} ({who}; interface is a "
                f"hand-set term, not biology)")
    lines.append("qualitative_answer: "
                 + _directional_answer(snapshot, injection, kind))
    lines.append("qualitative: " + _side_phrase(
        s["odor_left"], s["odor_right"], "odor") + "; " + _side_phrase(
        s["vision_left"], s["vision_right"], "vision"))
    if kind == "scenario":
        lines.append(f"scenario_question: {scenario}")
        active = {k: float(v) for k, v in (injection or {}).items()
                  if isinstance(v, (int, float)) and v > 0}
        if active:
            lines += [f"injected_{k} = {v:.2f} ({_band(v)}; "
                      f"translated from scenario text, NOT sensed)"
                      for k, v in sorted(active.items())]
        else:
            lines.append("injected: none (no channel injected)")
    return "\n".join(lines)


class ReadoutTranslator:
    def __init__(self, client: OllamaClient | None = None):
        self.client = client

    def translate_grounded(self, snapshot: dict, kind: str = "explain",
                           injection: dict | None = None,
                           scenario: str = ""):
        """Grounded readout -> (text, provenance, grounding dict).

        Qualitative-first prompt over a flat fact sheet; output citing
        numbers absent from the snapshot is rejected once, retried
        with feedback naming the rejected numbers (no-digits rewrite),
        then the directional snapshot template. ``grounding`` always
        carries ``fallback_reason`` (None on LLM success;
        ``validator_rejected:<numbers>`` / ``provider_error:<detail>``
        / ``empty_output`` / ``no_llm_client`` otherwise) and
        ``attempts``, so a fallback is diagnosable from the payload.
        """
        if self.client is None:
            return snapshot_template(snapshot, injection, kind, scenario), \
                "template_fallback_not_llm", \
                {"validated": True, "rejected_numbers": [],
                 "snapshot_tick": snapshot.get("tick"),
                 "fallback_reason": "no_llm_client", "attempts": 0}
        prompt = (
            "You explain a Drosophila connectome SIMULATION readout. "
            "Answer the question in your first sentence, directionally "
            "(which way it turns/thrusts/escapes, or what the injected "
            "channel pushes toward), in 2-3 plain sentences, no "
            "markdown. Prefer qualitative words (weak/moderate/strong, "
            "left/right, forward, escape) -- you do not need any "
            "numbers. If you use a number, copy it exactly from the "
            "fact sheet below; never compute percentages, differences, "
            "ranges or estimates, and never invent sensor values or "
            f"counts (there are exactly {len(PANEL_SENSORS)} sensors). "
            + ("Distinguish injected channels (translated from the "
               "scenario, not sensed, acting over the next ticks) "
               "from sensed values, and note the snapshot commands "
               "predate the injection. " if kind == "scenario" else
               "This is Explain: nothing was injected. ")
            + "State it is a simulation, not a real fly measurement. "
            "Fact sheet:\n"
            + _fact_sheet(snapshot, injection, kind, scenario))
        reason = "empty_output"
        rejected: list[str] = []
        attempts = 0
        for attempt in range(2):
            attempts = attempt + 1
            try:
                text = strip_markdown(
                    _generate(self.client, prompt, max_tokens=220).strip())
            except Exception as exc:
                # Provider already retried internally where safe;
                # retrying a timeout here would only double latency.
                reason = _provider_error_reason(exc)
                break
            if not text:
                reason = "empty_output"
                prompt += ("\nYour previous reply was empty. Reply "
                           "with the 2-3 sentence explanation now, "
                           "qualitative words only, no digits.")
                continue
            grounding = validate_grounded_text(text, snapshot, injection)
            if grounding["validated"]:
                grounding["attempts"] = attempts
                grounding["fallback_reason"] = None
                return text, (f"{getattr(self.client, 'provider', 'ollama')}"
                              f":{self.client.model}"), grounding
            rejected = grounding["rejected_numbers"]
            reason = "validator_rejected:" + ",".join(rejected[:6])
            prompt += (
                "\nYour previous reply was rejected for citing numbers "
                "not in the fact sheet: " + ", ".join(rejected[:6]) +
                ". Rewrite the same answer with NO digits at all -- "
                "qualitative words only (left/right, weak/moderate/"
                "strong, forward, escape), still answering the "
                "question directionally in the first sentence.")
        grounding = {"validated": False, "rejected_numbers": rejected,
                     "snapshot_tick": snapshot.get("tick"),
                     "fallback_reason": reason, "attempts": attempts}
        return snapshot_template(snapshot, injection, kind, scenario), \
            "template_fallback_not_llm", grounding

    def translate(self, scenario, modalities, motor):
        """Legacy pipeline readout; now grounding-validated too."""
        snapshot = {"tick": None, "state": "pipeline", "mode": "cli",
                    "sensory": {}, "commands": motor, "components": {}}
        if self.client is not None:
            prompt = ("A Drosophila connectome simulation was run. Scenario: "
                      + scenario + f"\nSensory activations: {modalities}\n"
                      f"Motor readout (0-1): {motor}\nIn 2-3 sentences, "
                      "describe the fly's likely behaviour directionally. "
                      "Prefer qualitative words; cite only numbers given "
                      "here, copied exactly. State it is a simulation "
                      "readout, not a real fly measurement.")
            for attempt in range(2):
                try:
                    text = strip_markdown(
                        _generate(self.client, prompt,
                                  max_tokens=220).strip())
                except Exception:
                    break
                if not text:
                    continue
                grounding = validate_grounded_text(
                    text, snapshot, modalities)
                if grounding["validated"]:
                    return text, f"{getattr(self.client, 'provider', 'ollama')}:{self.client.model}"
                prompt += ("\nRejected numbers: " +
                           ", ".join(grounding["rejected_numbers"][:6]) +
                           ". Rewrite with no digits, qualitative only.")
        top = sorted(motor.items(), key=lambda kv: -kv[1])[:3]
        desc = ", ".join(f"{k}={v:.2f}" for k, v in top) or "no motor activity"
        return (f"Simulation readout (template, not LLM): strongest motor "
                f"outputs {desc}.", "template_fallback_not_llm")
