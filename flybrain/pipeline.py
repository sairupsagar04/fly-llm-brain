"""Scenario -> (translator) -> connectome dynamics -> (translator) -> summary.

The LLM only translates at the periphery (see translator.py); the dynamics
in the middle are deterministic code the LLM cannot override.

Decoding uses the same population decoder as the live bridge
(``decoder.decode_calibrated``), so ``pure_connectome=True`` here
means exactly what it means on the server: every interface
steering term (odor/vision/looming/taste/learning) disabled,
labelled, with mode + connectome/interface shares on the result.
Scenario modalities map to decoder channels the same way the
server's scenario injection does (vision -> vision_center +
0.8*vision looming, olfaction -> both antennae, gustatory ->
taste intensity only, no invented valence).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from .connectome import Connectome, simulate, sensory_from_modalities
from .decoder import decode_calibrated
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
    # Pure-connectome labelling (2026-12-31): steering_mode is
    # decoder.PURE_CONNECTOME_KIND or CALIBRATED_KIND; shares are
    # per-command connectome vs interface absolute-magnitude
    # shares from decode_calibrated.
    pure_connectome: bool = False
    steering_mode: str = "calibrated_with_labelled_interface_steering"
    command_components: dict = field(default_factory=dict)
    command_shares: dict = field(default_factory=dict)
    silenced_ids: list = field(default_factory=list)
    def to_dict(self): return asdict(self)


def channels_from_modalities(modalities: dict) -> dict:
    """Scenario modalities -> decoder channels (server parity).

    Bilateral channels get the same value on both sides: a text
    scenario carries no side information, so no odor/vision
    difference is invented. Gustatory stays taste intensity
    (``gustatory``) with no sweet/bitter valence.
    """
    g = lambda k: float(modalities.get(k, 0.0) or 0.0)
    return {
        "vision_center": g("vision"),
        "vision_left": g("vision"),
        "vision_right": g("vision"),
        "looming": 0.8 * g("vision"),
        "odor_left": g("olfaction"),
        "odor_right": g("olfaction"),
        "gustatory": g("gustatory"),
        "mechanosensory": g("mechanosensory"),
    }


def _brain_source(conn: Connectome) -> str:
    return conn.load_report.get(
        "brain_source",
        "malecns" if "MaleCNS" in conn.source_label
        else "flywire" if "FlyWire" in conn.source_label
        else "custom")


def run_scenario(conn: Connectome, scenario: str, steps=None,
                 client: OllamaClient | None = None, use_llm=True,
                 mode="rate", return_sim=False, decay=0.35, gain=1.6,
                 excitatory_gain=1.0, inhibitory_gain=1.0,
                 scenario_translator=None, readout_translator=None,
                 pure_connectome=False, silenced_ids=None):
    """mode: 'rate' (default leaky tanh) or 'spiking' (LIF, steps = time steps).

    ``pure_connectome`` disables all interface steering terms in
    the decoder (see decoder.pure_connectome_info); the result
    carries ``pure_connectome``, ``steering_mode``,
    ``command_components`` and ``command_shares`` either way.
    ``silenced_ids`` zeroes those neurons every sim step
    (graph-level ablation; unknown ids raise).
    """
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
        sim = simulate_spiking(conn, sensory, steps=used_steps,
                               excitatory_gain=excitatory_gain,
                               inhibitory_gain=inhibitory_gain,
                               silenced_ids=silenced_ids)
        diagnostics = {"total_spikes": sum(sim.spike_counts), "params": sim.params}
    else:
        sim = simulate(conn, sensory, steps=used_steps, decay=decay, gain=gain,
                       excitatory_gain=excitatory_gain,
                       inhibitory_gain=inhibitory_gain,
                       silenced_ids=silenced_ids)
        diagnostics = dict(sim.diagnostics); diagnostics["params"] = sim.params
    motor = sim.motor_readout(conn)
    commands = decode_calibrated(
        sim.motor_population_readout(conn),
        channels_from_modalities(modalities),
        brain_source=_brain_source(conn), mode=mode,
        population_by_side=sim.motor_population_by_side(conn),
        pure_connectome=bool(pure_connectome))
    text, iprov = rt.translate(scenario, modalities, motor)
    result = RunResult(scenario, conn.source_label, modalities, prov, motor,
                       text, iprov, used_steps, conn.n, conn.edges, mode,
                       list(conn.load_report.get("warnings", [])),
                       dict(reading.confidences), list(reading.errors),
                       reading.valid, diagnostics, commands,
                       bool(pure_connectome), commands["steering_mode"],
                       commands["components"], commands["shares"],
                       list(sim.params.get("silenced_ids", [])))
    return (result, sim) if return_sim else result
