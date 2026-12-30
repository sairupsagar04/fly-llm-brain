"""Selectable brain source registry (Phase 6).

Default is MaleCNS since 2026-12-30: sensitivity parity passed
after measured per-brain cruise escape baseline calibration +
vectorised spiking (see decoder.MALECNS_ESCAPE_CALIBRATION and
UPGRADE_PLAN Phase 6). FlyWire remains selectable via --brain
flywire or FLYBRAIN_BRAIN=flywire; explicitly
requesting a missing brain is a hard error, never a silent fallback
(that would mislabel the brain in health/HUD). The legacy synthetic
fallback survives only for the unrequested default path.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BRAINS = {
    "flywire": {
        "dir": "data-flywire", "connections": "connections.csv",
        "label": "FlyWire FAFB v783 subcircuit (CC BY-NC 4.0)",
        "license": "CC BY-NC 4.0 -- FlyWire Consortium, "
                   "non-commercial use only; see DATA_LICENSE.md",
        "attribution": "FlyWire FAFB v783 (Dorkenwald et al. 2024; "
                       "Schlegel et al. 2024 annotations)",
        "calibration_basis": "measured_on_flywire_extract",
    },
    "malecns": {
        "dir": "data-malecns", "connections": "connections.csv.gz.b64",
        "label": "MaleCNS v1.0 male CNS subcircuit (CC BY 4.0)",
        "license": "CC BY 4.0 -- MaleCNS / Janelia FlyEM, "
                   "attribution required; see DATA_LICENSE.md",
        "attribution": "MaleCNS v1.0 (Berg et al., Cell 2026; "
                       "Janelia FlyEM, Google Research, Cambridge, "
                       "MRC LMB; see data-malecns/provenance.json)",
        "calibration_basis": "measured_on_malecns_extract_cruise_escape_baseline",
    },
}
SYNTHETIC = {
    "dir": "data", "connections": "connections.csv",
    "label": "SYNTHETIC SAMPLE (not FlyWire)",
    "license": None, "attribution": None,
    "calibration_basis": "synthetic_unmeasured",
}


def resolve_brain(brain=None, connections=None, neurons=None,
                  source_label=None, root=ROOT, env=None):
    root = Path(root)
    if bool(connections) != bool(neurons):
        raise ValueError("--connections and --neurons must be given together")
    if connections and neurons:
        return {"brain_source": "custom", "connections": str(connections),
                "neurons": str(neurons),
                "source_label": source_label or "custom connectome",
                "license": None, "attribution": None,
                "calibration_basis": "custom_unmeasured"}
    requested = brain
    if requested is None:
        environ = os.environ if env is None else env
        requested = (environ.get("FLYBRAIN_BRAIN") or "").strip().lower() or None
    else:
        requested = str(requested).strip().lower()
    explicit = requested is not None
    name = requested or "malecns"
    if name not in BRAINS:
        raise ValueError(
            f"unknown brain {name!r}; valid: {sorted(BRAINS)} "
            f"(set via --brain or FLYBRAIN_BRAIN)")
    spec = BRAINS[name]
    conn = root / spec["dir"] / spec["connections"]
    neur = root / spec["dir"] / "neurons.json"
    if not conn.exists() or not neur.exists():
        if explicit:
            raise FileNotFoundError(
                f"brain {name!r} requested but {conn} / {neur} missing; "
                f"run tools/extract_{name}.py first (no silent fallback)")
        # Unrequested default missing -> legacy labelled synthetic.
        conn = root / SYNTHETIC["dir"] / SYNTHETIC["connections"]
        neur = root / SYNTHETIC["dir"] / "neurons.json"
        return {"brain_source": "synthetic", "connections": str(conn),
                "neurons": str(neur),
                "source_label": source_label or SYNTHETIC["label"],
                "license": None, "attribution": None,
                "calibration_basis": SYNTHETIC["calibration_basis"]}
    return {"brain_source": name, "connections": str(conn),
            "neurons": str(neur),
            "source_label": source_label or spec["label"],
            "license": spec["license"], "attribution": spec["attribution"],
            "calibration_basis": spec["calibration_basis"]}
