"""Compare local Ollama models as scenario translators on edge cases.

Catches instruction-following drift between e.g. qwen2.5-coder:3b (a code
model) and a general-instruction small model: schema validity, parse
success, confidence behaviour, cross-model modality agreement and measured
latency. Unreachable models are reported as errors, never faked.
"""
from __future__ import annotations
import math, statistics, time
from .schema import MODALITIES
from .translator import ScenarioTranslator

EDGE_CASES = [
    {"name": "ambiguous_threat",
     "scenario": "something large moves nearby, maybe a shadow, maybe nothing"},
    {"name": "multi_sensor_conflict",
     "scenario": "sweet sugar taste and rotting vinegar smell, but a cold "
                 "wind gust and a looming dark shape approach"},
    {"name": "no_stimulus",
     "scenario": "the fly sits still in an empty, neutral chamber"},
    {"name": "negation",
     "scenario": "no food smell at all, and it is not hot, just bright light"},
    {"name": "metaphor_not_literal",
     "scenario": "the fly feels a storm of excitement about tomorrow"},
    {"name": "clear_food",
     "scenario": "ripe banana smell and sweet sugar taste on the surface"},
]


def _agreement(a: dict, b: dict) -> dict:
    va = [a.get(m, 0.0) for m in MODALITIES]
    vb = [b.get(m, 0.0) for m in MODALITIES]
    dot = sum(x * y for x, y in zip(va, vb))
    na, nb = math.sqrt(sum(x * x for x in va)), math.sqrt(sum(y * y for y in vb))
    cosine = dot / (na * nb) if na and nb else (1.0 if na == nb else 0.0)
    l1 = sum(abs(x - y) for x, y in zip(va, vb)) / len(MODALITIES)
    return {"cosine": round(cosine, 4), "mean_abs_diff": round(l1, 4)}


def compare_models(clients: dict, cases=None) -> dict:
    """clients: {label: OllamaClient-like with .generate/.model, or None}.
    None means deterministic keyword fallback (useful as a baseline)."""
    cases = cases or EDGE_CASES
    per_model, readings = {}, {}
    for label, client in clients.items():
        translator = ScenarioTranslator(client)
        rows, latencies = [], []
        for case in cases:
            t0 = time.perf_counter()
            reading = translator.translate(case["scenario"])
            latencies.append(time.perf_counter() - t0)
            readings.setdefault(case["name"], {})[label] = reading.modalities
            confs = [c for c in reading.confidences.values() if c is not None]
            rows.append({
                "case": case["name"], "valid": reading.valid,
                "legacy_form": reading.legacy_form,
                "provenance": reading.provenance, "errors": reading.errors,
                "modalities": {m: round(v, 3) for m, v in
                               reading.modalities.items() if v > 0},
                "mean_confidence": round(statistics.fmean(confs), 3)
                                   if confs else None,
            })
        per_model[label] = {
            "model": getattr(client, "model", None) or "keyword_fallback_not_llm",
            "schema_valid_rate": round(
                sum(r["valid"] for r in rows) / len(rows), 3) if rows else 0,
            "legacy_form_rate": round(
                sum(r["legacy_form"] for r in rows) / len(rows), 3) if rows else 0,
            "mean_latency_seconds": round(statistics.fmean(latencies), 3)
                                    if latencies else None,
            "cases": rows,
        }
    labels = list(clients)
    pairwise = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            per_case = {name: _agreement(readings[name][a], readings[name][b])
                        for name in readings}
            pairwise[f"{a} vs {b}"] = {
                "mean_cosine": round(statistics.fmean(
                    v["cosine"] for v in per_case.values()), 4) if per_case else None,
                "per_case": per_case,
            }
    return {"edge_cases": [c["name"] for c in cases], "models": per_model,
            "pairwise_agreement": pairwise,
            "note": "Agreement is not correctness: two models can agree and "
                    "both be wrong. Schema validity + negation/no-stimulus "
                    "cases are the drift signals to inspect."}
