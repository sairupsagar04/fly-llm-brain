"""Scenario -> (translator) -> connectome dynamics -> (translator) -> summary.

The LLM only translates at the periphery (see translator.py); the dynamics
in the middle are deterministic code the LLM cannot override.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from .connectome import Connectome, simulate, sensory_from_modalities
from .decoder import decode_motor
from .spiking import simulate_spiking
from .ollama_client import OllamaClient
from .translator import ReadoutTranslator, ScenarioTranslator

@dataclass
class RunResult:
    scenario: str; source_label: str; modalities: dict; modality_provenance: str
    motor: dict; interpretation: str; interpretation_provenance: str
    steps: int; neurons: int; edges: int
    mode: str = "rate"
    validation_warnings: list = field(default_factory=list)
    sensory_confidences: dict = field(default_factory=dict)
    schema_errors: list = field(default_factory=list)
    schema_valid: bool = True
    diagnostics: dict = field(default_factory=dict)
    commands: dict = field(default_factory=dict)
    def to_dict(self): return asdict(self)

def run_scenario(conn: Connectome, scenario: str, steps=None,
                 client: OllamaClient | None = None, use_llm=True,
                 mode="rate", return_sim=False, decay=0.35, gain=1.6,
                 excitatory_gain=1.0, inhibitory_gain=1.0,
                 scenario_translator=None, readout_translator=None):
    """mode: 'rate' (default leaky tanh) or 'spiking' (LIF, steps = time steps)."""
    if mode not in ("rate", "spiking"):
        raise ValueError(f"mode must be rate|spiking, got {mode!r}")
    if use_llm and client is None and scenario_translator is None \
            and readout_translator is None:
        client = OllamaClient()
    if not use_llm:
        client = None
    st = scenario_translator or ScenarioTranslator(client)
    rt = readout_translator or ReadoutTranslator(client)
    reading = st.translate(scenario)
    modalities, prov = reading.modalities, reading.provenance
    sensory = sensory_from_modalities(conn, modalities)
    used_steps = steps if steps is not None else (60 if mode == "spiking" else 12)
    if mode == "spiking":
        sim = simulate_spiking(conn, sensory, steps=used_steps)
        diagnostics = {"total_spikes": sum(sim.spike_counts), "params": sim.params}
    else:
        sim = simulate(conn, sensory, steps=used_steps, decay=decay, gain=gain,
                       excitatory_gain=excitatory_gain,
                       inhibitory_gain=inhibitory_gain)
        diagnostics = dict(sim.diagnostics); diagnostics["params"] = sim.params
    motor = sim.motor_readout(conn)
    text, iprov = rt.translate(scenario, modalities, motor)
    result = RunResult(scenario, conn.source_label, modalities, prov, motor,
                       text, iprov, used_steps, conn.n, conn.edges, mode,
                       list(conn.load_report.get("warnings", [])),
                       dict(reading.confidences), list(reading.errors),
                       reading.valid, diagnostics, decode_motor(motor))
    return (result, sim) if return_sim else result
