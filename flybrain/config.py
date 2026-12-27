"""JSON config + scenario presets (YAML-free: stdlib only).

Config keys (all optional): model, ollama_host, steps, mode, decay, gain,
excitatory_gain, inhibitory_gain, seed, cache_dir, source_label.
Unknown keys are an error, so a typo cannot silently change a run.
"""
from __future__ import annotations
import json
from pathlib import Path

DEFAULTS = {"model": "qwen2.5-coder:3b",
            "ollama_host": "http://localhost:11434",
            "steps": None, "mode": "rate", "decay": 0.35, "gain": 1.6,
            "excitatory_gain": 1.0, "inhibitory_gain": 1.0,
            "seed": 0, "cache_dir": None, "source_label": None,
            "normalize": "post"}


def load_config(path=None, overrides=None) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config must be a JSON object")
        unknown = set(data) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg.update(data)
    if overrides:
        unknown = set(overrides) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config overrides: {sorted(unknown)}")
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg["normalize"] not in ("post", "sqrt", "none"):
        raise ValueError("normalize must be post|sqrt|none")
    if cfg["mode"] not in ("rate", "spiking"):
        raise ValueError("mode must be rate|spiking")
    if not 0.0 <= float(cfg["decay"]) < 1.0:
        raise ValueError("decay must be in [0,1)")
    return cfg


def load_presets(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    presets = data.get("presets", data) if isinstance(data, dict) else None
    if not isinstance(presets, dict) or not presets:
        raise ValueError("presets file must contain a non-empty 'presets' object")
    for name, preset in presets.items():
        if not isinstance(preset, dict) or "scenario" not in preset:
            raise ValueError(f"preset {name!r} needs a 'scenario' string")
    return presets
