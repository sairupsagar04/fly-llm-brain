"""Repeatable benchmark / sanity scenarios for the connectome simulation.

These are *internal consistency* benchmarks, not biological validation:
they check that distinct sensory patterns give distinct motor readouts,
silence stays silent, stronger input does not weaken the top response,
results are deterministic, and rate vs spiking modes agree on the winning
action family. On the bundled synthetic sample the expected top actions are
known; on real FlyWire data the same checks run but ``expected_top`` is
reported, not asserted as ground truth (pass ``expect_sample=False``).
Timings are measured with time.perf_counter and reported as measured.
"""
from __future__ import annotations
import time
from .connectome import Connectome, simulate, sensory_from_modalities
from .spiking import simulate_spiking

SCENARIOS = [
    {"name": "looming_vision", "modalities": {"vision": 0.95},
     "expected_top_any": ["flight", "stop", "escape_jump"]},
    {"name": "food_smell_taste", "modalities": {"olfaction": 0.95, "gustatory": 0.95},
     "expected_top_any": ["proboscis_extend", "walk"]},
    {"name": "wind_gust", "modalities": {"mechanosensory": 0.95},
     "expected_top_any": None},
    {"name": "hot_dry", "modalities": {"thermosensory": 0.9, "hygrosensory": 0.9},
     "expected_top_any": None},
    {"name": "silence", "modalities": {}, "expected_top_any": []},
]


def _top(motor):
    return next(iter(motor), None) if motor else None


def run_benchmarks(conn: Connectome, steps=12, spiking_steps=60,
                   expect_sample=True) -> dict:
    checks, scenarios = [], []

    def check(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    t0 = time.perf_counter()
    rate_results = {}
    for sc in SCENARIOS:
        sensory = sensory_from_modalities(conn, sc["modalities"])
        sim = simulate(conn, sensory, steps=steps)
        motor = sim.motor_readout(conn)
        rate_results[sc["name"]] = motor
        scenarios.append({"name": sc["name"], "modalities": sc["modalities"],
                          "motor": {k: round(v, 4) for k, v in motor.items()},
                          "top": _top(motor)})
        if sc["name"] == "silence":
            check("silence_is_silent", all(v == 0 for v in sim.final),
                  f"max |activation| = {max((abs(v) for v in sim.final), default=0)}")
        elif expect_sample and sc["expected_top_any"]:
            check(f"{sc['name']}_top_action",
                  _top(motor) in sc["expected_top_any"],
                  f"top={_top(motor)} expected one of {sc['expected_top_any']}")
    rate_seconds = time.perf_counter() - t0

    check("vision_vs_food_differ",
          _top(rate_results["looming_vision"]) != _top(rate_results["food_smell_taste"]),
          f"vision top={_top(rate_results['looming_vision'])}, "
          f"food top={_top(rate_results['food_smell_taste'])}")

    weak = simulate(conn, sensory_from_modalities(conn, {"vision": 0.3}),
                    steps=steps).motor_readout(conn)
    strong = rate_results["looming_vision"]
    check("stronger_input_not_weaker",
          max(strong.values(), default=0) >= max(weak.values(), default=0),
          f"weak max={max(weak.values(), default=0):.3f} "
          f"strong max={max(strong.values(), default=0):.3f}")

    again = simulate(conn, sensory_from_modalities(conn, {"vision": 0.95}),
                     steps=steps).motor_readout(conn)
    check("deterministic_repeat", again == strong, "identical repeat readout")

    t0 = time.perf_counter()
    spike = simulate_spiking(
        conn, sensory_from_modalities(conn, {"vision": 0.95}), steps=spiking_steps)
    spike_motor = spike.motor_readout(conn)
    spike_silence = simulate_spiking(conn, {}, steps=spiking_steps)
    spiking_seconds = time.perf_counter() - t0
    check("spiking_vision_reaches_motor",
          max(spike_motor.values(), default=0) > 0,
          f"top={_top(spike_motor)} value={max(spike_motor.values(), default=0):.3f} "
          f"total spikes={sum(spike.spike_counts)}")
    check("spiking_silence_is_silent", sum(spike_silence.spike_counts) == 0,
          f"silence spikes={sum(spike_silence.spike_counts)}")
    if expect_sample:
        check("spiking_agrees_with_rate_family",
              _top(spike_motor) in ("flight", "stop", "escape_jump"),
              f"spiking top={_top(spike_motor)}")

    return {
        "source_label": conn.source_label,
        "neurons": conn.n, "edges": conn.edges,
        "expect_sample": expect_sample,
        "scenarios": scenarios,
        "spiking_vision_motor": {k: round(v, 4) for k, v in spike_motor.items()},
        "checks": checks,
        "passed": sum(1 for c in checks if c["passed"]),
        "total": len(checks),
        "all_passed": all(c["passed"] for c in checks),
        "timings_seconds": {"rate_scenarios": round(rate_seconds, 4),
                            "spiking_runs": round(spiking_seconds, 4)},
        "note": "Internal consistency checks only; not biological validation. "
                "Expected top actions apply to the synthetic sample.",
    }
