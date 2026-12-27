"""Strict sensory-injection schema for LLM output.

Canonical form the LLM is asked for:
  {"sensory": [{"modality": "vision", "intensity": 0.9, "confidence": 0.8},
               {"modality": "olfaction", "intensity": 0.4, "confidence": 0.6}]}
Rules (validated, never silently repaired):
- modality must be one of MODALITIES (unknown modality = error, entry dropped)
- intensity and confidence are required numbers in [0,1]; out-of-range or
  non-numeric = error, entry dropped (no clamping in strict mode)
- duplicate modality entries = error, first wins
- extra keys are reported, not fatal
A legacy flat form {"vision": 0.9, ...} is accepted only with
allow_legacy=True and is flagged in the result, confidence = None.
Deterministic fallback (keyword) is separate and always labelled.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field

MODALITIES = ["vision", "olfaction", "mechanosensory",
              "gustatory", "thermosensory", "hygrosensory"]

SENSORY_SCHEMA = {
    "type": "object",
    "required": ["sensory"],
    "properties": {"sensory": {"type": "array", "items": {
        "type": "object",
        "required": ["modality", "intensity", "confidence"],
        "properties": {
            "modality": {"enum": MODALITIES},
            "intensity": {"type": "number", "minimum": 0, "maximum": 1},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        }}}},
}


@dataclass
class SensoryReading:
    modalities: dict          # modality -> intensity 0..1 (all 6 keys)
    confidences: dict         # modality -> confidence or None
    provenance: str
    valid: bool = True
    errors: list = field(default_factory=list)
    legacy_form: bool = False

    def to_dict(self):
        return {"modalities": self.modalities,
                "confidences": self.confidences,
                "provenance": self.provenance, "valid": self.valid,
                "errors": self.errors, "legacy_form": self.legacy_form}


def _extract_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None, "no JSON object in model output"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"


def _check_number(value, label, errors):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{label}: not a number ({value!r})")
        return None
    if not 0.0 <= float(value) <= 1.0:
        errors.append(f"{label}: {value} outside [0,1] (not clamped)")
        return None
    return float(value)


def parse_sensory_schema(text, provenance="llm", allow_legacy=True) -> SensoryReading:
    """Validate model text against SENSORY_SCHEMA. Invalid entries are
    dropped and reported; the caller decides fallback. Never invents a
    modality the model did not name."""
    modalities = {m: 0.0 for m in MODALITIES}
    confidences = {m: None for m in MODALITIES}
    data, err = _extract_json(text)
    if data is None or not isinstance(data, dict):
        return SensoryReading(modalities, confidences, provenance,
                              valid=False, errors=[err or "not a JSON object"])
    errors = []
    if "sensory" not in data:
        if allow_legacy and any(k in data for k in MODALITIES):
            for k in MODALITIES:
                if k in data:
                    v = _check_number(data[k], k, errors)
                    if v is not None:
                        modalities[k] = v
            unknown = [k for k in data if k not in MODALITIES]
            if unknown:
                errors.append(f"unknown keys ignored: {unknown}")
            return SensoryReading(modalities, confidences, provenance,
                                  valid=not errors, errors=errors,
                                  legacy_form=True)
        return SensoryReading(modalities, confidences, provenance, valid=False,
                              errors=["missing required 'sensory' array"])
    entries = data["sensory"]
    if not isinstance(entries, list):
        return SensoryReading(modalities, confidences, provenance, valid=False,
                              errors=["'sensory' must be an array"])
    extra = [k for k in data if k != "sensory"]
    if extra:
        errors.append(f"extra top-level keys ignored: {extra}")
    seen = set()
    for pos, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"sensory[{pos}]: not an object")
            continue
        mod = entry.get("modality")
        if mod not in MODALITIES:
            errors.append(f"sensory[{pos}]: unknown modality {mod!r}")
            continue
        if mod in seen:
            errors.append(f"sensory[{pos}]: duplicate modality {mod!r}, first wins")
            continue
        seen.add(mod)
        if "intensity" not in entry or "confidence" not in entry:
            errors.append(f"sensory[{pos}] {mod}: intensity and confidence required")
            continue
        inten = _check_number(entry["intensity"], f"{mod}.intensity", errors)
        conf = _check_number(entry["confidence"], f"{mod}.confidence", errors)
        if inten is None or conf is None:
            continue
        modalities[mod] = inten
        confidences[mod] = conf
    return SensoryReading(modalities, confidences, provenance,
                          valid=not errors, errors=errors)
