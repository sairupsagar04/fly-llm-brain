"""Deterministic run artifacts: JSONL run log + CSV activation trace."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path


def run_fingerprint(result_dict: dict, config: dict | None = None) -> str:
    """Stable hash of inputs+config (not wall-clock), so identical runs
    fingerprint identically and a changed result is detectable."""
    payload = {"scenario": result_dict.get("scenario"),
               "source_label": result_dict.get("source_label"),
               "modalities": result_dict.get("modalities"),
               "mode": result_dict.get("mode"),
               "steps": result_dict.get("steps"),
               "config": config or {}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def append_run_log(path, result_dict: dict, config: dict | None = None,
                   seed=None) -> dict:
    record = {"fingerprint": run_fingerprint(result_dict, config),
              "seed": seed, "config": config or {}, "result": result_dict}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def write_trace_csv(path, conn, sim) -> str:
    """Step-by-step firing/activation trace: step, neuron, role, value.
    Only non-zero values are written (silence stays visibly silent)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "neuron_id", "role", "modality_or_action", "value"])
        for step, row in enumerate(sim.history):
            for neuron, value in zip(conn.neurons, row):
                if value != 0.0:
                    w.writerow([step, neuron.id, neuron.role,
                                neuron.modality or neuron.action,
                                f"{value:.6f}"])
    return str(path)
