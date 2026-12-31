"""FastAPI + bidirectional WebSocket bridge: browser <-> connectome.

Run:  pip install -r requirements-server.txt
      python3 -m flybrain.server            # http://localhost:8000
      uvicorn flybrain.server:app --port 8000

Contract:
- GET /health -> {status, connectome:{...}, ollama:{available,model},
  llm_status, server_time, tick_ms:{last,avg,max,...}, load_warnings,
  decoder_filter, persistent_state}  (ollama probe is cached 10s,
  never blocks ticks; tick_ms is measured tick compute, rolling window)
- WS /ws: server streams TickPayload at ~18 Hz; each payload carries a
  per-session monotonic ``seq`` (never resets, even on world reset),
  ``server_time`` {wall_unix, monotonic_s} stamped at payload assembly,
  measured ``tick_ms`` compute, filtered ``commands`` plus unfiltered
  ``commands_raw``, and the decoder-filter constants. Client sends mutation
  messages {type: place_food|place_obstacle|spawn_threat|set_light|
  run_scenario|explain|set_mode|pause|reset, ...}. Mutations go through
  a bounded asyncio.Queue and are applied by the tick loop only -- no
  concurrent mutation of world state.
- LLM is strictly async/event-driven: run_scenario / explain / major
  state transition spawn a background task (translator in a thread);
  the tick loop never waits on Ollama. Latest result rides subsequent
  ticks. If the LLM provider (Ollama local / Inferway hosted) is unreachable, llm.status="offline" and the UI
  shows "LLM offline -- connectome running directly" (no fake text).
- Replay/share: fixed dt=1/18 always; WS set_seed/export_session
  (json|csv)/import_session + GET /session/export carry seed/
  scenario/brain/mode/data_hash/git_sha. GF cut silences DNp01
  in-graph (merged with user silenced set). Conflict + chase
  missions; client moves the chase dot via set_moving_dot.
- Pure-connectome toggle: WS {type: set_pure_connectome, on} disables
  ALL interface steering terms (odor/vision/looming/taste/learning);
  payload exposes pure_connectome, steering_mode and command_shares.
  Neuron tools: WS inspect_neuron/search_neurons/set_silenced/
  silence_neuron/clear_silenced (silencing zeroes activation every
  sim step) + GET /neuron/{id}, GET /neurons/search?q=. Real-vs-
  shuffled bench: WS run_shuffle_bench / GET|POST /shuffle_bench
  (background, cached; /health carries the summary only).
- Modes: connectome_rate | connectome_spiking (server-side). Evolved
  MLP / reflex modes are browser-local; set_mode for those is acked
  with mode_owner="browser" so the UI can switch source honestly.
- Phase 1 persistent state: rate mode carries the activation vector
  across ticks (fewer steps/tick, since state integrates instead of
  restarting from a=0); spiking mode carries membrane/refractory/
  previous-spike state. Both reset on ``reset`` and on mode change.
  Decoded commands pass an interface low-pass + output deadband
  (decoder.CommandFilter, labelled not-biology in every payload).
- Phase 2 population decoder: steering uses the population MEAN per
  motor action (max-per-action stays as ``motor_raw`` audit), E/I
  rebalancing inside the sim (inhibitory_gain 0.6 both modes,
  measured -- decoder.calibration_info), per-action interface gains,
  and a bilateral-difference interface term labelled
  ``interface_not_connectome_not_biology``. Every payload splits
  turn/escape into connectome vs interface components
  (``command_components``) plus ``decoder_calibration`` constants,
  ``motor_population`` (+ by-side), world object ``counts`` and a
  bounded ``events`` log (placements/mode/clear/reset, tick+text).
  Mutations include ``clear_objects`` (foods/obstacles/threat).
"""
import argparse, asyncio, csv, hashlib, io, os, subprocess, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .connectome import (channel_coverage, load_connectome,
                         sensory_from_channels, simulate)
from .decoder import (EXCITATORY_GAIN, RATE_INHIBITORY_GAIN,
                      SPIKING_INHIBITORY_GAIN, CommandFilter,
                      calibration_info, decode_calibrated, filter_info,
                      pathways_payload, pure_connectome_info)
from .neuron_tools import (inspect_neuron, neuron_tools_info,
                           search_neurons, validate_silenced)
from .shuffle_bench import run_shuffle_bench, shuffle_bench_summary
from .brains import resolve_brain
from .experiment import (VALIDATION_PANEL, gf_neuron_ids, honesty_info,
                         run_giant_fiber_experiment)
from .llm_provider import make_llm_client
from .causality import TrialRunner, causality_info, causality_payload
from .missions import MissionRunner, missions_info
from .learning import AssociativeMemory, learning_info
from .spiking import simulate_spiking
from .translator import PANEL_SENSORS, ReadoutTranslator, ScenarioTranslator
from .world import (COLLISION_CORRECTION_TICKS, COLLISION_DEEP_FRACTION,
                    COLLISION_IMPULSE_MAX, COLLISION_IMPULSE_TAU_S,
                    PLACED_OBSTACLE_DIMS, Food, Obstacle, World,
                    channels_from_sensory, sense, step_body,
                    terrain_height)

ROOT = Path(__file__).resolve().parent.parent
TICK_HZ = 18
# Fixed-step replay (round 2): simulation dt is ALWAYS 1/18 s,
# regardless of wall-clock jitter or a caller-supplied dt. The WS
# loop sleeps to pace delivery; it never stretches sim time.
FIXED_DT = 1.0 / TICK_HZ
DEFAULT_SEED = 11
_DATA_HASH_CACHE: dict = {}


def git_sha() -> str:
    """Best-effort code revision for export provenance.

    Env first (Render sets RENDER_GIT_COMMIT; GIT_SHA for other
    hosts), then a local git checkout. Unknown is reported as
    unknown -- never invented.
    """
    for key in ("GIT_SHA", "RENDER_GIT_COMMIT"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=2)
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown-not-a-git-checkout"


def data_hash(brain_source: str) -> str:
    """SHA-256 over the loaded extract files for this brain.

    Covers neurons + connections (+ provenance) so a replay
    bundle can prove it ran on the same data. Cached; missing
    files hash as their absence, labelled in the digest input.
    """
    if brain_source in _DATA_HASH_CACHE:
        return _DATA_HASH_CACHE[brain_source]
    dirs = {"malecns": "data-malecns", "flywire": "data-flywire"}
    folder = ROOT / dirs.get(brain_source, "data")
    h = hashlib.sha256()
    h.update(brain_source.encode())
    for name in ("neurons.json", "connections.csv",
                 "connections.csv.gz.b64", "provenance.json"):
        f = folder / name
        h.update(name.encode())
        if f.exists():
            h.update(f.read_bytes())
        else:
            h.update(b"<absent>")
    digest = h.hexdigest()
    _DATA_HASH_CACHE[brain_source] = digest
    return digest
# Last LLM fallback reason across sessions, surfaced in /health so a
# template_fallback_not_llm is diagnosable without a live WS session
# (fix A: previously the reason was discarded entirely). Enum-like
# strings only -- validator_rejected:<numbers> / provider_error:<...>
# / empty_output / no_llm_client; never keys, headers or prompt text.
_LAST_LLM_FALLBACK: dict = {"reason": None, "at_unix": None}
# Giant-fiber sweep is deterministic (fixed seeds): cache the result
# per (brain_source, trials) so repeat clicks are instant, and
# precompute the default sweep in a background thread at startup so
# the first click usually hits the cache. First-ever run on Render
# free CPU took ~81 s with progress shown (2026-12-30).
_GF_RESULT_CACHE: dict = {}
_GF_INFLIGHT: dict = {}  # (brain,trials) -> {"done":int,"total":int}
# Real-vs-shuffled benchmark: deterministic per (brain, seeds),
# expensive (~tens of seconds on MaleCNS), so it runs in a
# background thread on demand and is cached; /health only ever
# reports the cached summary, never computes it inline.
_SHUFFLE_RESULT_CACHE: dict = {}
_SHUFFLE_INFLIGHT: dict = {}  # (brain,seeds) -> {"done","total"}
_SHUFFLE_ERRORS: dict = {}


def shuffle_bench_state(brain_source, seeds=20) -> dict:
    """Cached shuffle-bench summary for health/tick payloads."""
    key = (brain_source, int(seeds))
    if key in _SHUFFLE_RESULT_CACHE:
        return shuffle_bench_summary(_SHUFFLE_RESULT_CACHE[key],
                                     status="done")
    if key in _SHUFFLE_INFLIGHT:
        return {"status": "running",
                "progress": dict(_SHUFFLE_INFLIGHT[key]),
                "verdict": None}
    if key in _SHUFFLE_ERRORS:
        return {"status": "error",
                "error": _SHUFFLE_ERRORS[key], "verdict": None}
    # Fall back to any cached/inflight bench for this brain so
    # /health reflects a bench run at a different seed count.
    for (brain, n), result in _SHUFFLE_RESULT_CACHE.items():
        if brain == brain_source:
            return shuffle_bench_summary(result, status="done")
    for (brain, n), prog in _SHUFFLE_INFLIGHT.items():
        if brain == brain_source:
            return {"status": "running", "progress": dict(prog),
                    "verdict": None}
    return shuffle_bench_summary(None, status="not_run")


def trigger_shuffle_bench(conn, brain_source, seeds=20, sync=False):
    """Start (or join) the cached shuffle bench; returns state.

    Background thread, never the tick loop. ``sync=True`` is for
    tests/CLI-style callers on small graphs.
    """
    seeds = max(2, min(40, int(seeds)))
    key = (brain_source, seeds)
    if key in _SHUFFLE_RESULT_CACHE or key in _SHUFFLE_INFLIGHT:
        return shuffle_bench_state(brain_source, seeds)
    _SHUFFLE_ERRORS.pop(key, None)
    _SHUFFLE_INFLIGHT[key] = {"done": 0, "total": seeds}

    def run():
        try:
            result = run_shuffle_bench(
                conn, brain_source=brain_source, seeds=seeds,
                progress=lambda d, t: _SHUFFLE_INFLIGHT.__setitem__(
                    key, {"done": d, "total": t}))
            _SHUFFLE_RESULT_CACHE[key] = result
        except Exception as exc:  # bench never kills the sim
            _SHUFFLE_ERRORS[key] = exc.__class__.__name__
        finally:
            _SHUFFLE_INFLIGHT.pop(key, None)

    if sync:
        run()
    else:
        import threading
        threading.Thread(target=run, daemon=True,
                         name="shuffle-bench").start()
    return shuffle_bench_state(brain_source, seeds)
# Persistent-state step budgets per tick. Rate: 4 steps x 18 Hz = 72
# integration steps/s carried across ticks (was 12 steps from a=0 every
# tick); steady state is the same fixed point, reached by integration.
# Spiking: 20 x 1 ms steps/tick with carried membrane (was 60 from
# reset, ~115 ms pure-Python on the FlyWire extract -- over budget).
RATE_STEPS_PER_TICK = 4
SPIKING_STEPS_PER_TICK = 20
# Phase 2 mode-switch warm-up: first tick in a mode whose carried
# state is empty (session start / after reset / first switch into
# spiking) pre-rolls the sim on the current injection before the
# command is decoded, so motors do not flatline/ramp for seconds
# while membrane/activation state integrates from rest (playtest
# Fix 2). Warm-up steps are reported in payload brain_state.
RATE_WARMUP_STEPS = 32
SPIKING_WARMUP_STEPS = 120
MAJOR_TRANSITIONS = {("FORAGING", "EVADING"), ("CRUISING", "EVADING"),
                     ("AVOIDING", "EVADING")}


def server_time() -> dict:
    """Wall + monotonic timestamps (wall for display, monotonic for dt)."""
    wall = time.time()
    return {
        "wall_unix": wall,
        "wall_iso_utc": datetime.fromtimestamp(
            wall, tz=timezone.utc).isoformat(),
        "monotonic_s": time.monotonic(),
    }


POOL_ALIASES = {"lplc2":"LPLC2","lc4":"LC4","dnp01":"DNp01","dna":"DNa","orn":"ORN","gustatory":"gustatory","lc10":"LC10"}
def resolve_neuron_ids(conn, nid):
    """Exact id, else pool/type alias -> all matching neuron ids."""
    nid=str(nid)
    if nid in conn.index: return [nid]
    q=POOL_ALIASES.get(nid.lower(), nid)
    try:
        res=search_neurons(conn,q,limit=500)
    except Exception:
        return []
    ids=[str(r.get("id")) for r in res.get("results",[]) if r.get("id") is not None]
    # exact type match filter if available
    exact=[str(r["id"]) for r in res.get("results",[]) if str(r.get("type","")).lower()==q.lower()]
    return exact or ids[:50]


class TickStats:
    """Measured tick-compute durations (ms), rolling window.

    ``avg``/``max`` are over the last ``window`` ticks (default 180 =
    10 s at 18 Hz) so a single startup spike does not pin max forever;
    ``total_ticks`` counts every recorded tick. Values are None until
    the first tick is recorded -- never fabricated zeros.
    """

    def __init__(self, window=180):
        self.window = window
        self._samples: deque = deque(maxlen=window)
        self.total_ticks = 0

    def record(self, ms: float):
        self._samples.append(float(ms))
        self.total_ticks += 1

    def snapshot(self) -> dict:
        budget = 1000.0 / TICK_HZ
        if not self._samples:
            return {"last": None, "avg": None, "max": None, "samples": 0,
                    "total_ticks": self.total_ticks,
                    "window_ticks": self.window,
                    "budget_ms": round(budget, 3),
                    "over_budget_in_window": 0}
        return {
            "last": round(self._samples[-1], 3),
            "avg": round(sum(self._samples) / len(self._samples), 3),
            "max": round(max(self._samples), 3),
            "samples": len(self._samples),
            "total_ticks": self.total_ticks,
            "window_ticks": self.window,
            "budget_ms": round(budget, 3),
            "over_budget_in_window": sum(
                1 for s in self._samples if s > budget),
        }


def load_warnings(conn) -> dict:
    """Load-report warnings surfaced to /health (never hidden).

    Unreachable motor neurons and missing modalities come straight
    from the loader's validation report; absent fields report as
    None/[] rather than invented values.
    """
    report = conn.load_report or {}
    return {
        "warnings": list(report.get("warnings", [])),
        "unreachable_motor_neurons": report.get(
            "unreachable_motor_neurons"),
        "missing_modalities": list(report.get("missing_modalities", [])),
        "isolated_neurons": report.get("isolated_neurons"),
        "reachable_from_sensory": report.get("reachable_from_sensory"),
    }


def persistent_state_info() -> dict:
    return {
        "rate": {"carried": "activation_vector",
                 "steps_per_tick": RATE_STEPS_PER_TICK,
                 "reset_on": ["reset"],
                 "warmup_steps_on_cold_entry": RATE_WARMUP_STEPS},
        "spiking": {"carried": "membrane+refractory+prev_spikes",
                    "steps_per_tick": SPIKING_STEPS_PER_TICK,
                    "reset_on": ["reset"],
                    "warmup_steps_on_cold_entry": SPIKING_WARMUP_STEPS,
                    "readout_window": "per_tick_spike_counts"},
        "note": "Persistence integrates state across ticks. "
                "Mode switches PRESERVE both modes' carried state "
                "and the command filter (Phase 2, playtest Fix 2: "
                "switching must not flatline motors); only reset "
                "clears state, and a cold entry pre-rolls warm-up "
                "steps on the current injection. Steering "
                "calibration is Phase 2 (decoder_calibration); see "
                "README sensitivity table.",
    }


def health_payload(conn, client, llm_available, normalize="post",
                   tick_stats: TickStats | None = None,
                   llm_provider: str | None = None,
                   brain_spec: dict | None = None,
                   llm_last_fallback: dict | None = None) -> dict:
    spec = brain_spec or {}
    brain_source = spec.get("brain_source") or conn.load_report.get(
        "brain_source", "malecns" if "MaleCNS" in conn.source_label
        else "flywire" if "FlyWire" in conn.source_label else "custom")
    """Full /health body. Pure function so tests need no FastAPI."""
    warnings = load_warnings(conn)
    return {
        "status": "ok",
        "server_time": server_time(),
        "tick_ms": (tick_stats.snapshot() if tick_stats is not None
                    else TickStats().snapshot()),
        "load_warnings": warnings,
        "decoder_filter": filter_info(),
        "decoder_calibration": calibration_info(
            brain_source, spec.get("calibration_basis")),
        "persistent_state": persistent_state_info(),
        "collision": {
            "kind": "spread_positional_correction_plus_impulse",
            "correction_ticks": COLLISION_CORRECTION_TICKS,
            "deep_fraction": COLLISION_DEEP_FRACTION,
            "impulse_max_m_s": COLLISION_IMPULSE_MAX,
            "impulse_tau_s": COLLISION_IMPULSE_TAU_S,
        },
        "connectome": {
            "source_label": conn.source_label, "neurons": conn.n,
            "edges": conn.edges, "normalize": normalize,
            "sign_counts": conn.load_report.get("sign_counts"),
            "channel_coverage": channel_coverage(conn),
            "warnings": warnings["warnings"],
            "unreachable_motor_neurons":
                warnings["unreachable_motor_neurons"],
            "missing_modalities": warnings["missing_modalities"],
            "brain_source": brain_source,
            "calibration_basis": spec.get("calibration_basis"),
            "license": spec.get("license") or (
                "CC BY-NC 4.0 -- FlyWire Consortium, "
                "non-commercial use only; see DATA_LICENSE.md"
                if brain_source == "flywire" else None),
            "attribution": spec.get("attribution") or (
                "FlyWire FAFB v783 (Dorkenwald et al. "
                "2024; Schlegel et al. 2024 annotations)"
                if brain_source == "flywire" else None),
        },
        # Generic provider block (ollama = local, inferway = hosted
        # free lane).  "ollama" kept as a legacy alias for older
        # frontends; it mirrors the same values, never a second LLM.
        "llm_provider": llm_provider or (
            getattr(client, "provider", None) if client else "none"),
        "llm": {"provider": llm_provider or (
                    getattr(client, "provider", None) if client else "none"),
                "available": bool(client and llm_available),
                "model": client.model if client else None,
                "host": client.host if client else None,
                # Why the most recent Explain/scenario fell back to
                # the template (None if the last one was real LLM
                # output or none has run). "LLM OK" availability and
                # grounded-output success are different facts; this
                # keeps them from being conflated again.
                "last_fallback_reason": (
                    llm_last_fallback or _LAST_LLM_FALLBACK)["reason"],
                "last_fallback_at_unix": (
                    llm_last_fallback or _LAST_LLM_FALLBACK)["at_unix"]},
        "ollama": {"available": bool(client and llm_available),
                   "model": client.model if client else None,
                   "host": client.host if client else None},
        "llm_status": "connected" if client and llm_available
                      else "connectome-only",
        "tick_hz": TICK_HZ,
        "modes": ["connectome_rate", "connectome_spiking"],
        "giant_fiber": {"neurons": gf_neuron_ids(conn),
                        "ablation": "set_gf_cut silences DNp01 in "
                                    "the graph (activation clamped "
                                    "to 0 every sim step, merged "
                                    "with the user silenced set; "
                                    "recurrent effects removed, "
                                    "not readout zeroing); "
                                    "interface term unchanged/labelled"},
        "replay": {"fixed_dt_s": FIXED_DT, "tick_hz": TICK_HZ,
                   "default_seed": DEFAULT_SEED,
                   "data_hash": data_hash(brain_source),
                   "git_sha": git_sha(),
                   "export": "WS export_session / GET "
                             "/session/export; import via WS "
                             "import_session"},
        "pure_connectome": pure_connectome_info(),
        "neuron_tools": neuron_tools_info(),
        "shuffle_bench": shuffle_bench_state(brain_source),
        "validation_panel": VALIDATION_PANEL,
        "honesty": honesty_info(brain_source),
        "missions": missions_info(),
        "causality": causality_info(),
        "learning": learning_info(),
    }


class Session:
    """One browser connection's world + connectome steering state."""

    def __init__(self, conn, client,
                 tick_stats: TickStats | None = None):
        self.conn = conn
        self.client = client
        self.seed = DEFAULT_SEED
        self.scenario = "free_roam"
        self._export_requested = None  # None | 'json' | 'csv'
        self.world = World.fresh(seed=self.seed)
        self.mode = "connectome_rate"
        self.paused = False
        # Phase 0/1 instrumentation + persistent brain state. ``seq``
        # is per-session and monotonic for the session's whole life --
        # deliberately NOT reset by the reset mutation, so a client
        # interpolation buffer can never see sequence go backwards.
        self.seq = 0
        # Brain source drives per-brain decoder calibration (Phase 6
        # MaleCNS cruise escape baseline). create_app stamps it into
        # load_report; direct Session use defaults to FlyWire gains.
        self.brain_source = conn.load_report.get(
            "brain_source",
            "malecns" if "MaleCNS" in conn.source_label
            else "flywire" if "FlyWire" in conn.source_label else "custom")
        self.tick_stats = tick_stats if tick_stats is not None else TickStats()
        self._activation: list | None = None   # rate-mode carried state
        self._spike_state = None               # spiking carried state
        self._command_filter = CommandFilter()
        self.mutations: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.llm = {"status": "offline" if client is None else "idle",
                    "prompt_summary": "", "sensory_injection": {},
                    "interpreted_intent": "", "active_neurons": [],
                    "reasoning": "", "latency_ms": 0,
                    "provenance": "none", "request_id": 0,
                    "kind": "idle", "pending_since_ms": None,
                    "grounding": None, "fallback_reason": None}
        self._llm_task: asyncio.Task | None = None
        self._last_llm_at = 0.0
        self._llm_request_id = 0
        self._last_snapshot: dict = {}
        self._last_auto_transition: tuple | None = None
        self._prev_state = "CRUISING"
        self.scenario_channels: dict = {}
        # Bounded server event log (placements / mode / clear /
        # reset / light / pause): tick + text, newest last. Rides
        # every payload so the UI log can show user intent, not
        # just state transitions (playtest Fix 1/4). Bounded at 50
        # so a long session cannot grow the payload without limit.
        self.events: deque = deque(maxlen=50)
        # Giant-fiber ablation toggle (live) + experiment result.
        # Round 2 true silencing: gf_cut clamps the DNp01 neurons
        # themselves to 0 every sim step (merged into the silenced
        # set passed to propagation), so their recurrent/downstream
        # effects are gone -- not merely a zeroed readout pool.
        # The labelled interface looming term is unchanged.
        self.gf_cut = False
        self.experiment: dict = {"status": "idle", "result": None,
                                 "error": None}
        self._experiment_task: asyncio.Task | None = None
        # Mission Mode: server-owned stimulus->decision->outcome
        # scoring (flybrain/missions.py). _gf_cut_before_mission
        # restores the user's ablation toggle after escape trials.
        self.mission = MissionRunner()
        self._gf_cut_before_mission: bool | None = None
        # Viewer-placed / randomised trials: stimulus + measurement
        # only (flybrain/causality.py); guided-tour missions are the
        # demoted, labelled scripted-stimulus sequence.
        self.trial = TrialRunner()
        # Odor->food associative learning (modelled Rescorla-Wagner
        # plasticity, flybrain/learning.py -- not connectome).
        self.learning = AssociativeMemory()
        # Pure-connectome toggle (default OFF): disables ALL
        # interface steering terms in decode_calibrated. Odor
        # steering is expected to fail in this mode on MaleCNS;
        # payload shares show it instead of hiding it.
        self.pure_connectome = False
        # Graph-level neuron silencing (activation zeroed every
        # sim step). gf_cut DNp01 ids are merged into this set at
        # propagation time; this field stays the USER's own set so
        # restoring the giant fiber never un-silences user picks.
        self.silenced_ids: set = set()
        # Neuron inspect/search results ride tick payloads (the WS
        # is a stream; there is no separate response channel).
        self.neuron_inspect: dict | None = None
        self.neuron_search: dict | None = None
        self._inspect_id: str | None = None
        self._inspect_tick = -10**9
        self._last_final: list | None = None

    def _log_event(self, kind: str, text: str):
        self.events.append({"tick": self.world.tick, "type": kind,
                            "text": text})

    def gf_silenced_ids(self) -> list:
        """DNp01 ids clamped by gf_cut (empty when intact)."""
        return gf_neuron_ids(self.conn) if self.gf_cut else []

    def effective_silenced_ids(self) -> list:
        """User silenced set merged with GF-cut DNp01 silencing."""
        return sorted(set(self.silenced_ids)
                      | set(self.gf_silenced_ids()))

    def provenance(self) -> dict:
        """Stamp carried by every export (JSON + CSV)."""
        return {"seed": self.seed, "scenario": self.scenario,
                "brain": self.brain_source, "mode": self.mode,
                "data_hash": data_hash(self.brain_source),
                "git_sha": git_sha(), "fixed_dt_s": FIXED_DT,
                "tick": self.world.tick, "gf_cut": self.gf_cut,
                "pure_connectome": self.pure_connectome}

    def export_session(self) -> dict:
        """Share/replay bundle: seed/scenario/brain/mode + world.

        Re-importing on the same data hash + code revision and
        stepping fixed dt reproduces the run's stimulus layout;
        brain-state vectors are deliberately not bundled (a replay
        starts from rest, like a reset, and says so).
        """
        w = self.world
        return {
            "format": "fly-llm-brain-session/v1",
            **self.provenance(),
            "silenced_ids": sorted(self.silenced_ids),
            "gf_silenced_ids": self.gf_silenced_ids(),
            "world": {
                "pos": list(w.pos), "heading": w.heading,
                "light_on": w.light_on,
                "foods": [{"pos": list(f.pos),
                           "kind": getattr(f, "kind", "sugar")}
                          for f in w.foods],
                "obstacles": [{"pos": list(o.pos),
                               "radius": o.radius,
                               "height": o.height, "kind": o.kind}
                              for o in w.obstacles],
                "threat": list(w.threat) if w.threat else None,
                "moving_dot": (list(w.moving_dot)
                               if w.moving_dot else None),
                "moving_dot_vel": list(w.moving_dot_vel),
            },
            "mission": self.mission.mission_id,
            "trial": {"kind": self.trial.kind,
                      "seed": self.trial.seed},
            "events": list(self.events),
            "replay_note": "fixed dt=1/18; brain state restarts "
                           "from rest on import (warm-up applies)",
        }

    def export_csv(self) -> str:
        """CSV export; provenance rides as #-comment header lines
        so the file is self-describing without breaking parsers
        that skip comments, plus a provenance row in the body."""
        prov = self.provenance()
        buf = io.StringIO()
        for k in ("seed", "scenario", "brain", "mode",
                  "data_hash", "git_sha", "fixed_dt_s"):
            buf.write(f"# {k}={prov[k]}\n")
        writer = csv.writer(buf)
        writer.writerow(["kind", "tick", "type", "text",
                         "seed", "brain", "mode", "data_hash",
                         "git_sha"])
        writer.writerow(["provenance", prov["tick"], "export", "",
                         prov["seed"], prov["brain"], prov["mode"],
                         prov["data_hash"], prov["git_sha"]])
        for e in self.events:
            writer.writerow(["event", e.get("tick"), e.get("type"),
                             e.get("text"), prov["seed"],
                             prov["brain"], prov["mode"],
                             prov["data_hash"], prov["git_sha"]])
        return buf.getvalue()

    def import_session(self, bundle) -> list:
        """Adopt an export bundle. Returns honesty warnings.

        Brain/data mismatches are warned, not hidden: this session
        cannot swap its loaded connectome, so it keeps its brain
        and says the replay is not on identical data/code.
        """
        warnings = []
        if not isinstance(bundle, dict) or \
                bundle.get("format") != "fly-llm-brain-session/v1":
            return ["not a fly-llm-brain-session/v1 bundle; "
                    "nothing imported"]
        if bundle.get("brain") not in (None, self.brain_source):
            warnings.append(
                f"bundle brain {bundle.get('brain')!r} != session "
                f"brain {self.brain_source!r}; keeping session brain")
        if bundle.get("data_hash") not in (
                None, data_hash(self.brain_source)):
            warnings.append("data_hash mismatch: replay is not on "
                            "identical extract data")
        if bundle.get("git_sha") not in (None, git_sha()):
            warnings.append("git_sha differs from running code; "
                            "behaviour may differ")
        try:
            self.seed = int(bundle.get("seed", DEFAULT_SEED))
        except (TypeError, ValueError):
            self.seed = DEFAULT_SEED
            warnings.append("bad seed in bundle; using default")
        self.scenario = str(bundle.get("scenario") or "imported")
        mode = bundle.get("mode")
        if mode in ("connectome_rate", "connectome_spiking"):
            self.mode = mode
        self.gf_cut = bool(bundle.get("gf_cut", False))
        self.pure_connectome = bool(
            bundle.get("pure_connectome", False))
        try:
            self.silenced_ids = set(validate_silenced(
                self.conn, bundle.get("silenced_ids") or []))
        except KeyError as exc:
            warnings.append(f"silenced ids rejected ({exc}); "
                            "keeping previous set")
        spec = bundle.get("world") or {}
        w = World.fresh(seed=self.seed)
        w.pos = [float(v) for v in (spec.get("pos")
                                    or [0.0, 1.6, 6.0])][:3]
        w.heading = float(spec.get("heading", 0.3))
        w.light_on = bool(spec.get("light_on", True))
        w.foods, w.obstacles = [], []
        for f in spec.get("foods") or []:
            w.next_id += 1
            w.foods.append(Food(w.next_id,
                                [float(v) for v in f["pos"]][:3],
                                str(f.get("kind", "sugar"))))
        for o in spec.get("obstacles") or []:
            w.next_id += 1
            w.obstacles.append(Obstacle(
                w.next_id, [float(v) for v in o["pos"]][:3],
                float(o.get("radius", 0.6)),
                float(o.get("height", 1.15)),
                str(o.get("kind", "rock"))))
        w.threat = ([float(v) for v in spec["threat"]][:3]
                    if spec.get("threat") else None)
        w.threat_until = 999.0 if w.threat else 0.0
        w.moving_dot = ([float(v) for v in spec["moving_dot"]][:3]
                        if spec.get("moving_dot") else None)
        w.moving_dot_vel = [float(v) for v in
                            (spec.get("moving_dot_vel")
                             or [0, 0, 0])][:3]
        self.world = w
        self.mission.stop(); self.trial.stop()
        self.scenario_channels = {}
        self._reset_brain_state()
        return warnings

    def _reset_brain_state(self):
        """Drop carried connectome + filter state (reset / mode change)."""
        self._activation = None
        self._spike_state = None
        self._command_filter.reset()

    # ---- mutations (applied only from tick loop) ----
    def apply(self, msg: dict):
        import math
        t = msg.get("type")
        w = self.world
        pos = msg.get("pos") or [0, 0, 0]
        x, z = float(pos[0]), float(pos[2])
        if t == "place_food":
            # kind: "sugar" (default, feeding) | "bitter" (gustatory
            # rejection control, fix B). Unknown kinds read as sugar.
            kind = str(msg.get("kind", "sugar"))
            if kind not in ("sugar", "bitter"):
                kind = "sugar"
            w.next_id += 1
            w.foods = (w.foods + [Food(w.next_id,
                        [x, terrain_height(x, z) + 0.32, z], kind)])[-6:]
            self._log_event("place_food",
                            f"{kind} placed at ({x:.1f}, {z:.1f})")
        elif t == "place_obstacle":
            kind = str(msg.get("kind", "rock"))
            if kind not in PLACED_OBSTACLE_DIMS:
                kind = "rock"
            # Flight-height dims (world.PLACED_OBSTACLE_DIMS): at the
            # old branch height 0.3 the vision rays at cruise
            # altitude never hit a placed obstacle (PROX stayed 0).
            radius, height = PLACED_OBSTACLE_DIMS[kind]
            w.next_id += 1
            w.obstacles.append(Obstacle(
                w.next_id, [x, terrain_height(x, z), z],
                radius, height, kind))
            self._log_event(
                "place_obstacle",
                f"{kind} obstacle placed at ({x:.1f}, {z:.1f}) "
                f"r={radius} h={height}")
        elif t == "remove_obstacle":
            if w.obstacles:
                gone = w.obstacles.pop()
                self._log_event("remove_obstacle",
                                f"removed {gone.kind} obstacle "
                                f"#{gone.id}")
            else:
                self._log_event("remove_obstacle",
                                "remove obstacle: none to remove")
        elif t == "clear_objects":
            cleared = w.clear_objects()
            self._log_event(
                "clear_objects",
                f"cleared objects: {cleared['foods']} food, "
                f"{cleared['obstacles']} obstacles, "
                f"{cleared['threat']} threat, "
                f"{cleared.get('moving_dot', 0)} moving dot")
        elif t == "spawn_threat":
            at = msg.get("pos")
            clamped = False
            if at:
                threat = [float(at[0]), float(at[1]), float(at[2])]
                # A threat placed far away is invisible and its
                # looming channel stays ~0 (playtest). Pull it to
                # at most 2.2 m from the fly so it is seen and
                # looming is strong; the clamp is logged, not silent.
                d = math.dist(w.pos, threat)
                if d > 2.2:
                    f = 2.2 / d
                    threat = [w.pos[i] + (threat[i] - w.pos[i]) * f
                              for i in range(3)]
                    clamped = True
                w.threat = threat
            else:
                # Default: close and dead ahead (1.7 m, slightly
                # above) so looming ~0.59 immediately, not the old
                # 2.6 m / looming 0.37 that decayed unnoticed.
                w.threat = [w.pos[0] + math.sin(w.heading) * 1.7,
                            w.pos[1] + 0.35,
                            w.pos[2] - math.cos(w.heading) * 1.7]
            w.threat_until = w.time + 3.2
            self._log_event(
                "spawn_threat",
                f"threat spawned at ({w.threat[0]:.1f}, "
                f"{w.threat[1]:.1f}, {w.threat[2]:.1f})"
                + (" (pulled to 2.2 m for visibility)" if clamped
                   else ""))
        elif t == "set_light":
            w.light_on = bool(msg.get("on", True))
            self._log_event("set_light",
                            f"light {'on' if w.light_on else 'low'}")
        elif t == "pause":
            self.paused = bool(msg.get("paused", True))
            self._log_event("pause",
                            "paused" if self.paused else "resumed")
        elif t == "reset":
            keep = (w.obstacles, w.foods, w.light_on)
            if isinstance(msg.get("seed"), int):
                self.seed = int(msg["seed"])
            self.scenario = "free_roam"
            self.world = World.fresh(seed=self.seed)
            self.world.obstacles, self.world.foods, self.world.light_on = keep
            self.scenario_channels = {}
            self.mission.stop()
            self.trial.stop()
            if self._gf_cut_before_mission is not None:
                self.gf_cut = self._gf_cut_before_mission
                self._gf_cut_before_mission = None
            self._reset_brain_state()  # seq intentionally keeps counting
            self._log_event("reset",
                            "fly reset (placed objects kept; "
                            "clear_objects removes them)")
        elif t == "set_mode":
            mode = str(msg.get("mode", ""))
            if mode in ("connectome_rate", "connectome_spiking"):
                if mode != self.mode:
                    self.mode = mode
                    # Phase 2 (playtest Fix 2): do NOT reset brain
                    # or filter state on mode switch -- resetting
                    # zeroed/ramped motors for seconds. Both modes'
                    # carried state is preserved; a cold entry is
                    # warmed up in tick() instead.
                    self._log_event("set_mode", f"mode -> {mode} "
                                    "(state preserved)")
            elif mode:
                # Browser-owned modes (MLP/reflex): backend mode is
                # unchanged; log it so UI/backend labels can be
                # reconciled instead of silently disagreeing.
                self._log_event(
                    "set_mode",
                    f"mode request {mode} is browser-owned; "
                    f"backend stays {self.mode}")
        elif t == "set_gf_cut":
            self.gf_cut = bool(msg.get("cut", True))
            self._log_event(
                "set_gf_cut",
                "giant fiber CUT (DNp01 silenced in graph: "
                "activation clamped to 0 every sim step, merged "
                "with user silenced set; recurrent effects "
                "removed; interface term unchanged)"
                if self.gf_cut else
                "giant fiber restored (DNp01 intact; user "
                "silenced set unchanged)")
        elif t == "set_seed":
            try:
                self.seed = int(msg.get("seed", DEFAULT_SEED))
            except (TypeError, ValueError):
                self._log_event("set_seed", "bad seed ignored")
            else:
                self.world.reseed(self.seed)
                self._log_event(
                    "set_seed",
                    f"replay seed -> {self.seed} (fixed dt=1/18)")
        elif t == "export_session":
            self._export_requested = (
                "csv" if str(msg.get("format", "json")).lower()
                == "csv" else "json")
            self._log_event(
                "export_session",
                f"session export ({self._export_requested}) "
                f"seed={self.seed} scenario={self.scenario} "
                f"brain={self.brain_source} mode={self.mode} "
                f"data_hash={data_hash(self.brain_source)[:12]}… "
                f"git_sha={git_sha()}")
        elif t == "import_session":
            warnings = self.import_session(msg.get("bundle"))
            self._log_event(
                "import_session",
                f"session imported seed={self.seed} "
                f"scenario={self.scenario}"
                + (f"; warnings: {'; '.join(warnings)}"
                   if warnings else "; provenance matches"))
        elif t in ("set_moving_dot", "move_dot"):
            # Client stimulus for chase: viewer moves the dot
            # (pointer/touch); server sensing + scoring unchanged.
            at = msg.get("pos") or [0, 1.7, 0]
            w.moving_dot = [float(at[0]), float(at[1]),
                            float(at[2])]
            vel = msg.get("vel") or [0, 0, 0]
            w.moving_dot_vel = [float(vel[0]), float(vel[1]),
                                float(vel[2])]
            self._log_event(
                "set_moving_dot",
                f"moving dot at ({w.moving_dot[0]:.1f}, "
                f"{w.moving_dot[2]:.1f}) vel={w.moving_dot_vel}")
        elif t == "clear_moving_dot":
            w.moving_dot = None
            w.moving_dot_vel = [0.0, 0.0, 0.0]
            self._log_event("clear_moving_dot", "moving dot cleared")
        elif t == "run_gf_experiment":
            self.trigger_gf_experiment(
                trials_per_cell=msg.get("trials_per_cell", 6))
        elif t == "start_trial":
            # Viewer-placed trial: exact position honoured (no
            # threat pull-in clamp), outcome measured honestly.
            self.mission.stop()
            self.scenario = f"trial:{msg.get('kind', '')}"
            line = self.trial.start(
                w, str(msg.get("kind", "")), msg.get("pos"),
                gf_cut=self.gf_cut)
            self._log_event("trial", line or
                            f"unknown trial {msg.get('kind')!r} ignored")
        elif t == "random_trial":
            self.mission.stop()
            import random as _random
            seed = msg.get("seed")
            if not isinstance(seed, int):
                # Deterministic by default: derive from the
                # session replay seed, never wall-clock random.
                seed = self.seed
            self.scenario = f"random_trial:{seed}"
            line = self.trial.start(
                w, "", None, randomise=True, seed=seed,
                gf_cut=self.gf_cut)
            self._log_event("trial", line or "random trial failed")
        elif t == "stop_trial":
            self.trial.stop()
            self._log_event("trial", "trial stopped")
        elif t == "start_mission":
            mid = str(msg.get("mission", ""))
            world = self.mission.start(mid, seed=self.seed)
            self.scenario = f"mission:{mid}"
            if world is None:
                self._log_event("mission",
                                f"unknown mission {mid!r} ignored")
            else:
                self.trial.stop()
                if self._gf_cut_before_mission is None:
                    self._gf_cut_before_mission = self.gf_cut
                self.world = world
                self.scenario_channels = {}
                self.paused = False
                self._reset_brain_state()
                if self.mission.desired_gf_cut is not None:
                    self.gf_cut = self.mission.desired_gf_cut
                self._log_event(
                    "mission",
                    f"mission started: {mid} -- stimulus set, "
                    f"pipeline flies, outcome scored honestly")
        elif t == "stop_mission":
            self.mission.stop()
            if self._gf_cut_before_mission is not None:
                self.gf_cut = self._gf_cut_before_mission
                self._gf_cut_before_mission = None
            self._log_event("mission", "mission stopped")
        elif t == "run_learning":
            result = self.learning.run_conditioning(
                trials=msg.get("trials", 20),
                extinction=msg.get("extinction", 6))
            self._log_event(
                "learning",
                "conditioning run: odor_a rewarded x"
                f"{msg.get('trials', 20)}, odor_b unrewarded, "
                f"extinction x{msg.get('extinction', 6)}; "
                f"weights {result['weights']} (modelled "
                "Rescorla-Wagner, not biology)")
        elif t == "reset_learning":
            self.learning.reset()
            self._log_event("learning", "associative memory reset")
        elif t == "set_pure_connectome":
            on = msg.get("on", msg.get("value", msg.get(
                "enabled", msg.get("pure_connectome", True))))
            self.pure_connectome = bool(on)
            self._log_event(
                "set_pure_connectome",
                "PURE CONNECTOME ON: all interface steering terms "
                "disabled (odor/vision/looming/taste/learning); "
                "odor sign is interface-carried on MaleCNS and "
                "is expected to fail -- shares in payload"
                if self.pure_connectome else
                "pure connectome off: labelled interface steering "
                "terms restored")
        elif t == "set_silenced":
            ids = msg.get("ids") or []
            try:
                validated = validate_silenced(self.conn, ids)
            except KeyError as exc:
                # Atomic reject: a typo must not silently silence
                # a subset and report success.
                self._log_event(
                    "set_silenced",
                    f"silence list rejected ({exc}); previous "
                    f"silenced set kept: {sorted(self.silenced_ids)}")
            else:
                self.silenced_ids = set(validated)
                self._log_event(
                    "set_silenced",
                    f"silenced neurons (activation zeroed every "
                    f"step): {validated or 'none'}")
        elif t == "silence_neuron":
            _ids = resolve_neuron_ids(self.conn, msg.get("id", ""))
            nid = _ids[0] if _ids else str(msg.get("id", ""))
            try:
                validate_silenced(self.conn, _ids or [nid])
            except KeyError:
                self._log_event(
                    "silence_neuron",
                    f"unknown neuron {nid!r}; nothing silenced")
            else:
                if bool(msg.get("silenced", True)):
                    self.silenced_ids.update(_ids or [nid])
                else:
                    self.silenced_ids.difference_update(_ids or [nid])
                neuron = self.conn.neurons[self.conn.index[nid]]
                self._log_event(
                    "silence_neuron",
                    f"{neuron.name or nid} ({nid}) "
                    f"{'SILENCED' if nid in self.silenced_ids else 'restored'}"
                    f"; silenced set: {sorted(self.silenced_ids)}")
        elif t == "clear_silenced":
            self.silenced_ids = set()
            self._log_event("clear_silenced",
                            "all silenced neurons restored")
        elif t == "inspect_neuron":
            _ids = resolve_neuron_ids(self.conn, msg.get("id", ""))
            nid = _ids[0] if _ids else str(msg.get("id", ""))
            try:
                self.neuron_inspect = inspect_neuron(
                    self.conn, nid, activity=self._last_final,
                    silenced_ids=self.silenced_ids,
                    top_k=msg.get("top_k", 12))
                self._inspect_id = nid
                self._inspect_tick = w.tick
                self._log_event(
                    "inspect_neuron",
                    f"inspect {self.neuron_inspect['name'] or nid} "
                    f"({nid}): in={self.neuron_inspect['in_degree']} "
                    f"out={self.neuron_inspect['out_degree']} "
                    f"activity={self.neuron_inspect['activity']}")
            except KeyError:
                self.neuron_inspect = {"error": "unknown_neuron",
                                       "id": nid}
                self._inspect_id = None
                self._log_event("inspect_neuron",
                                f"unknown neuron {nid!r}")
        elif t == "search_neurons":
            self.neuron_search = search_neurons(
                self.conn, msg.get("query", ""),
                activity=self._last_final,
                silenced_ids=self.silenced_ids,
                limit=msg.get("limit", 25))
            self._log_event(
                "search_neurons",
                f"search {msg.get('query')!r}: "
                f"{self.neuron_search['total']} match(es)")
        elif t == "run_shuffle_bench":
            try:
                seeds = int(msg.get("seeds", 20))
            except (TypeError, ValueError):
                seeds = 20
            state = trigger_shuffle_bench(
                self.conn, self.brain_source, seeds=seeds)
            self._log_event(
                "shuffle_bench",
                f"real-vs-shuffled bench ({seeds} seeds, pure "
                f"decode): {state['status']}"
                + (f" -- {state['verdict']}"
                   if state.get("verdict") else ""))
        elif t == "explain":
            # Explain NEVER injects: it explains the actual snapshot.
            self.trigger_llm("Explain the fly's current state.",
                             kind="explain")
        elif t == "run_scenario":
            self.trigger_llm(str(msg.get("scenario", "")).strip()
                             or "Explain the fly's current state.",
                             kind="scenario")

    def trigger_gf_experiment(self, trials_per_cell=6):
        """Background speed-sweep experiment; never blocks ticks."""
        if self._experiment_task and not self._experiment_task.done():
            return
        try:
            trials = max(1, min(12, int(trials_per_cell)))
        except (TypeError, ValueError):
            trials = 6
        cached = _GF_RESULT_CACHE.get((self.brain_source, trials))
        inflight = _GF_INFLIGHT.get((self.brain_source, trials))
        if cached is None and inflight is not None:
            # Join the startup precompute instead of starting a
            # second competing sweep (double work on shared CPU).
            self.experiment = {"status": "running", "result": None,
                               "error": None,
                               "progress": dict(inflight)}
            async def _join():
                while True:
                    await asyncio.sleep(0.5)
                    result = _GF_RESULT_CACHE.get(
                        (self.brain_source, trials))
                    if result is not None:
                        self.experiment = {
                            "status": "done", "result": result,
                            "error": None,
                            "progress": {"done": 5 * 2 * trials,
                                         "total": 5 * 2 * trials}}
                        return
                    cur = _GF_INFLIGHT.get((self.brain_source, trials))
                    if cur is None:
                        self.experiment = {
                            "status": "error", "result": None,
                            "error": "precompute_failed"}
                        return
                    self.experiment = {**self.experiment,
                                       "progress": dict(cur)}
            try:
                self._experiment_task = asyncio.create_task(_join())
            except RuntimeError:
                pass
            return
        if cached is not None:
            self.experiment = {"status": "done", "result": cached,
                               "error": None,
                               "progress": {"done": 5 * 2 * trials,
                                            "total": 5 * 2 * trials}}
            self._log_event("gf_experiment",
                            "giant-fiber experiment done "
                            "(deterministic cached result)")
            return
        self.experiment = {"status": "running", "result": None,
                           "error": None, "trials_per_cell": trials,
                           "progress": {"done": 0,
                                        "total": 5 * 2 * trials}}
        self._log_event("gf_experiment",
                        f"giant-fiber experiment started "
                        f"({trials} trials/cell, intact vs cut)")
        _GF_INFLIGHT[(self.brain_source, trials)] = {
            "done": 0, "total": 5 * 2 * trials}
        def _progress(done, total):
            _GF_INFLIGHT[(self.brain_source, trials)] = {
                "done": done, "total": total}
            if self.experiment.get("status") == "running":
                self.experiment = {**self.experiment,
                                   "progress": {"done": done,
                                                "total": total}}
        def run():
            return run_giant_fiber_experiment(
                self.conn, brain_source=self.brain_source,
                trials_per_cell=trials, progress=_progress)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:  # tests / sync callers
            try:
                result = run()
                _GF_RESULT_CACHE[(self.brain_source, trials)] = result
                _GF_INFLIGHT.pop((self.brain_source, trials), None)
                self.experiment = {"status": "done", "result": result,
                                   "error": None}
            except Exception as exc:
                _GF_INFLIGHT.pop((self.brain_source, trials), None)
                self.experiment = {"status": "error", "result": None,
                                   "error": exc.__class__.__name__}
            return
        async def _run():
            try:
                result = await asyncio.to_thread(run)
                _GF_RESULT_CACHE[(self.brain_source, trials)] = result
                _GF_INFLIGHT.pop((self.brain_source, trials), None)
                self.experiment = {"status": "done", "result": result,
                                   "error": None}
                self._log_event("gf_experiment",
                                "giant-fiber experiment done "
                                "(intact vs cut, CSV in panel)")
            except Exception as exc:  # experiment never kills sim
                _GF_INFLIGHT.pop((self.brain_source, trials), None)
                self.experiment = {"status": "error", "result": None,
                                   "error": exc.__class__.__name__}
        self._experiment_task = asyncio.create_task(_run())

    def trigger_llm(self, scenario: str, kind: str = "scenario"):
        """Event-driven LLM: background task, never in the tick loop.

        One request at a time (pending guard = dedupe: auto-Explain
        previously logged 3x for 1 click); every request gets a
        monotonic request_id the UI logs exactly once.
        """
        if self.client is None:
            self.llm = {**self.llm, "status": "offline",
                        "fallback_reason": "no_llm_client"}
            return
        if self._llm_task and not self._llm_task.done():
            return
        self._last_llm_at = time.monotonic()
        self._llm_request_id += 1
        rid = self._llm_request_id
        snapshot = dict(self._last_snapshot)
        self.llm = {**self.llm, "status": "pending",
                    "prompt_summary": scenario, "request_id": rid,
                    "kind": kind,
                    "pending_since_ms": int(time.time() * 1000),
                    "grounding": None, "fallback_reason": None}
        self._log_event("llm", f"LLM {kind} #{rid} started "
                               f"(snapshot tick {snapshot.get('tick')})")
        self._llm_task = asyncio.create_task(
            self._run_llm(scenario, kind, rid, snapshot))

    async def _run_llm(self, scenario: str, kind: str, rid: int,
                       snapshot: dict):
        started = time.monotonic()
        try:
            injection = {}
            reading_prov = "none_explain_no_injection"
            if kind == "scenario":
                reading = await asyncio.to_thread(
                    ScenarioTranslator(self.client).translate, scenario)
                injection = {k: round(v, 3) for k, v in
                             reading.modalities.items() if v > 0}
                reading_prov = reading.provenance
                # Validated injection rides next ticks (decays).
                self.scenario_channels = {
                    "vision_center": reading.modalities.get("vision", 0.0),
                    "looming": reading.modalities.get("vision", 0.0) * 0.8,
                    "odor_left": reading.modalities.get("olfaction", 0.0),
                    "odor_right": reading.modalities.get("olfaction", 0.0),
                    "gustatory": reading.modalities.get("gustatory", 0.0),
                    "mechanosensory": reading.modalities.get(
                        "mechanosensory", 0.0),
                }
            text, prov, grounding = await asyncio.to_thread(
                ReadoutTranslator(self.client).translate_grounded,
                snapshot, kind, injection, scenario)
            offline = prov.endswith("_not_llm") and \
                reading_prov.endswith("_not_llm")
            # Combined, diagnosable fallback reason: readout reason
            # (validator/provider/empty) plus scenario-translation
            # fallback when the injection itself was keyword-derived.
            reasons = []
            if grounding.get("fallback_reason"):
                reasons.append(grounding["fallback_reason"])
            if reading_prov.endswith("_not_llm"):
                reasons.append("scenario_translation_fallback")
            fallback_reason = ";".join(reasons) or None
            _LAST_LLM_FALLBACK["reason"] = fallback_reason
            _LAST_LLM_FALLBACK["at_unix"] = (
                int(time.time()) if fallback_reason else None)
            self.llm = {
                "status": "offline" if offline else "ok",
                "prompt_summary": scenario,
                "sensory_injection": injection,
                "interpreted_intent": text,
                "active_neurons": self.llm.get("active_neurons", []),
                "reasoning": text,
                "latency_ms": int((time.monotonic() - started) * 1000),
                "provenance": f"{reading_prov} / {prov}",
                "request_id": rid, "kind": kind,
                "pending_since_ms": None, "grounding": grounding,
                "fallback_reason": fallback_reason,
            }
        except Exception as exc:  # LLM failure never kills the sim
            _LAST_LLM_FALLBACK["reason"] = \
                f"provider_error:{exc.__class__.__name__}"
            _LAST_LLM_FALLBACK["at_unix"] = int(time.time())
            self.llm = {**self.llm, "status": "offline",
                        "pending_since_ms": None,
                        "fallback_reason":
                            _LAST_LLM_FALLBACK["reason"],
                        "provenance": f"error:{exc.__class__.__name__}"}

    _last_motor: dict = {}

    def tick(self, dt: float | None = None) -> dict:
        # Fixed-step: caller/wall dt is pacing only. Sim time
        # advances exactly 1/18 s per tick so replays match.
        dt = FIXED_DT
        tick_started = time.perf_counter()
        while not self.mutations.empty():
            self.apply(self.mutations.get_nowait())
        w = self.world
        sensory = sense(w)
        channels = channels_from_sensory(sensory)
        channels["learned_odor_bias"] = self.learning.bias()
        for k, v in self.scenario_channels.items():
            channels[k] = max(channels.get(k, 0.0), v)
        self.scenario_channels = {k: v * 0.92 for k, v in
                                  self.scenario_channels.items() if v > 0.02}
        inj = sensory_from_channels(self.conn, channels)
        # Persistent connectome state (Phase 1): carry activation /
        # membrane across ticks with fewer steps per tick. First tick
        # after construction/reset/mode-change starts from rest and is
        # labelled state_carried=False in the payload.
        # E/I balance calibration (Phase 2, decoder.calibration_info):
        # inhibitory_gain 0.6 in both modes, measured on the extract.
        # At 1.0 looming inhibits the escape pool and spiking DNp01
        # never spikes; at 0.6 cruise bias ~0 and escape responds.
        warmup_steps = 0
        silenced = self.effective_silenced_ids()
        if self.mode == "connectome_spiking":
            state_carried = self._spike_state is not None
            if not state_carried:
                warm = simulate_spiking(
                    self.conn, inj, steps=SPIKING_WARMUP_STEPS,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=SPIKING_INHIBITORY_GAIN,
                    state=None, silenced_ids=silenced)
                self._spike_state = warm.state
                warmup_steps = SPIKING_WARMUP_STEPS
            sim = simulate_spiking(
                self.conn, inj, steps=SPIKING_STEPS_PER_TICK,
                excitatory_gain=EXCITATORY_GAIN,
                inhibitory_gain=SPIKING_INHIBITORY_GAIN,
                state=self._spike_state, silenced_ids=silenced)
            self._spike_state = sim.state
            steps_per_tick = SPIKING_STEPS_PER_TICK
        else:
            state_carried = self._activation is not None
            if not state_carried:
                try:
                    from .fast import simulate_fast as _sf
                    _warm = _sf(self.conn, inj, steps=RATE_WARMUP_STEPS,
                                excitatory_gain=EXCITATORY_GAIN,
                                inhibitory_gain=RATE_INHIBITORY_GAIN,
                                initial=None, silenced_ids=silenced)
                except RuntimeError:
                    _warm = simulate(
                        self.conn, inj, steps=RATE_WARMUP_STEPS,
                        excitatory_gain=EXCITATORY_GAIN,
                        inhibitory_gain=RATE_INHIBITORY_GAIN,
                        initial=None, silenced_ids=silenced)
                self._activation = list(_warm.final)
                warmup_steps = RATE_WARMUP_STEPS
            try:
                from .fast import simulate_fast
                sim = simulate_fast(
                    self.conn, inj, steps=RATE_STEPS_PER_TICK,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=RATE_INHIBITORY_GAIN,
                    initial=self._activation, silenced_ids=silenced)
            except RuntimeError:
                sim = simulate(
                    self.conn, inj, steps=RATE_STEPS_PER_TICK,
                    excitatory_gain=EXCITATORY_GAIN,
                    inhibitory_gain=RATE_INHIBITORY_GAIN,
                    initial=self._activation, silenced_ids=silenced)
            self._activation = list(sim.final)
            steps_per_tick = RATE_STEPS_PER_TICK
        # Population-mean readout steers (Phase 2); max-per-action is
        # kept as motor_raw audit. decode_calibrated splits every
        # command into connectome vs labelled interface components.
        motor_raw = sim.motor_readout(self.conn)
        # No readout zeroing: when gf_cut, DNp01 was silenced
        # inside propagation above, so population/side readouts
        # already reflect the graph-level ablation (including
        # recurrent effects). Interface terms are untouched.
        motor_population = sim.motor_population_readout(self.conn)
        motor_by_side = sim.motor_population_by_side(self.conn)
        self._last_motor = motor_raw
        commands_raw = decode_calibrated(
            motor_population, channels,
            brain_source=self.brain_source, mode=self.mode,
            population_by_side=motor_by_side,
            pure_connectome=self.pure_connectome)
        self._last_final = list(sim.final)
        # Interface low-pass + output deadband (not biology); raw
        # (pre-filter, post-calibration) commands ride the payload.
        commands = self._command_filter.update(commands_raw, dt)
        if not self.paused:
            state = step_body(w, commands, sensory, dt)
        else:
            state = w.state
        # Mission scoring from the same sensory/commands/state the
        # payload reports. A replacement world = demo next mission
        # or escape trial 2 setup; adopt + reset brain like a reset.
        if not self.paused:
            replacement = self.mission.update(
                w, sensory, commands, state, dt)
            if self.mission.desired_gf_cut is not None:
                self.gf_cut = self.mission.desired_gf_cut
            elif self._gf_cut_before_mission is not None and \
                    self.mission.phase in ("success", "failed",
                                           "complete", "idle"):
                self.gf_cut = self._gf_cut_before_mission
                self._gf_cut_before_mission = None
            if replacement is not None:
                self.world = replacement
                w = replacement
                self.scenario_channels = {}
                self._reset_brain_state()
                self._log_event(
                    "mission",
                    f"mission stage: {self.mission.stage}")
            if self.mission.just_finished == "choice":
                # Explain why, grounded in the decision snapshot.
                self.trigger_llm(
                    "Explain why the fly chose as it did in the "
                    "sugar vs bitter choice test.",
                    kind="explain")
        # Live causality trace from this tick's real values, then
        # trial measurement against the same sensory/commands.
        causality = causality_payload(
            tick=w.tick, state=state, mode=self.mode,
            brain_source=self.brain_source, sensory=sensory,
            channels=channels, conn=self.conn, final=sim.final,
            components=commands_raw["components"], commands=commands,
            commands_raw=commands_raw, gf_cut=self.gf_cut,
            pure_connectome=self.pure_connectome,
            silenced_ids=silenced,
            gf_silenced_ids=self.gf_silenced_ids())
        if not self.paused:
            self.trial.update(w, sensory, commands, state,
                              causality, dt)
        transition = (self._prev_state, state)
        if transition in MAJOR_TRANSITIONS and \
                transition != self._last_auto_transition and \
                time.monotonic() - self._last_llm_at > 20:
            self._last_auto_transition = transition
            self.trigger_llm(
                f"State changed {self._prev_state} -> {state}",
                kind="explain")
        self._prev_state = state
        # Pathways graph is a 3 Hz UI readout, not motor control:
        # recomputing top-edges every tick starved Render (389 ms
        # tick, pose-age spikes). Cache 6 ticks, label its tick.
        cached = getattr(self, "_pathways_cache", None)
        if cached is None or w.tick - cached[0] >= 6 or w.tick < cached[0]:
            pathways = pathways_payload(self.conn, sim)
            pathways["pathways_tick"] = w.tick
            self._pathways_cache = (w.tick, pathways)
        else:
            pathways = cached[1]
        # Neuron inspect refresh at pathways cadence (6 ticks):
        # activity/contributions track the live vector without an
        # O(out-degree log) sort every tick for hub neurons.
        if self._inspect_id is not None and \
                w.tick - self._inspect_tick >= 6:
            try:
                self.neuron_inspect = inspect_neuron(
                    self.conn, self._inspect_id,
                    activity=self._last_final,
                    silenced_ids=self.silenced_ids)
                self._inspect_tick = w.tick
            except KeyError:
                self._inspect_id = None
        if isinstance(self.neuron_inspect, dict) and \
                "error" not in self.neuron_inspect and \
                self._inspect_id in self.conn.index:
            # Activity/silenced refresh every tick (cheap, exact);
            # edge contributions refresh at the 6-tick cadence
            # above and keep their own tick label.
            self.neuron_inspect = {
                **self.neuron_inspect,
                "activity": round(float(self._last_final[
                    self.conn.index[self._inspect_id]]), 6),
                "activity_tick": w.tick,
                "contributions_tick": self._inspect_tick,
                "silenced": self._inspect_id in silenced}
        # Exact snapshot Explain cites (Phase 3 grounding): the same
        # 8 panel sensors + commands + components the UI shows.
        self._last_snapshot = {
            "tick": w.tick, "state": state, "mode": self.mode,
            "sensory": {k: round(float(sensory.get(k, 0.0)), 4)
                        for k in PANEL_SENSORS},
            "commands": {k: round(commands[k], 4) for k in
                         ("turn", "thrust_signed", "escape", "climb")},
            "components": commands_raw["components"],
            "pure_connectome": self.pure_connectome,
            "steering_mode": commands_raw["steering_mode"],
            "command_shares": commands_raw["shares"],
            "silenced_ids": silenced,
            "counts": w.object_counts(),
        }
        self.llm = {**self.llm,
                    "active_neurons": pathways["top_motor_chain"]}
        self.seq += 1
        payload = {
            "seq": self.seq,
            "server_time": server_time(),
            "tick": w.tick,
            "fly": {"pos": [round(v, 3) for v in w.pos],
                    "vel": [round(v, 3) for v in w.vel],
                    "rot": [round(w.pitch, 3), round(w.heading, 3),
                            round(w.roll, 3)],
                    "wing_speed": round(w.wing_speed, 3)},
            "sensory": {k: (v if isinstance(v, list) or v is None
                            else round(v, 4))
                        for k, v in sensory.items()},
            "motor": {k: round(commands[k], 4) for k in
                      ("left_turn", "right_turn", "thrust", "escape",
                       "climb", "dive", "pitch")},
            "motor_raw": {k: round(v, 4) for k, v in motor_raw.items()},
            "motor_population": {k: round(v, 4) for k, v
                                 in motor_population.items()},
            "motor_population_by_side": {
                k: round(v, 4) for k, v in motor_by_side.items()},
            "command_components": {**commands_raw["components"],
                                   "gf_cut": self.gf_cut,
                                   "silenced_ids": silenced},
            "gf_cut": self.gf_cut,
            "gf_cut_kind": ("DNp01 silenced in graph"
                            if self.gf_cut else "intact"),
            "gf_silenced_ids": self.gf_silenced_ids(),
            "user_silenced_ids": sorted(self.silenced_ids),
            "effective_silenced_ids": silenced,
            "replay": self.provenance(),
            "pure_connectome": self.pure_connectome,
            "steering_mode": commands_raw["steering_mode"],
            "command_shares": commands_raw["shares"],
            "silenced_ids": silenced,
            "neuron_inspect": self.neuron_inspect,
            "neuron_search": self.neuron_search,
            "shuffle_bench": shuffle_bench_state(
                self.brain_source),
            "mission": self.mission.payload(),
            "causality": causality,
            "trial": self.trial.payload(),
            "experiment": self.experiment,
            "learning": self.learning.payload(),
            "decoder_calibration": calibration_info(self.brain_source),
            "events": list(self.events),
            "commands": {k: round(commands[k], 4) for k in
                         ("turn", "thrust_signed", "escape", "climb",
                          "proboscis_extend")},
            "commands_raw": {k: round(commands_raw[k], 4) for k in
                             ("turn", "thrust_signed", "escape", "climb",
                              "proboscis_extend")},
            "decoder_filter": filter_info(),
            "brain_state": {
                "persistent": True,
                "state_carried": state_carried,
                "steps_per_tick": steps_per_tick,
                "warmup_steps": warmup_steps,
                "carried": ("membrane+refractory+prev_spikes"
                            if self.mode == "connectome_spiking"
                            else "activation_vector"),
            },
            "state": state,
            "mode": self.mode,
            "llm": dict(self.llm),
            "pathways": pathways,
            "world": {
                "obstacles": [{"id": o.id, "pos": o.pos, "radius": o.radius,
                               "height": o.height, "kind": o.kind}
                              for o in w.obstacles],
                "foods": [{"id": f.id, "pos": f.pos,
                           "kind": getattr(f, "kind", "sugar")}
                          for f in w.foods],
                "threat": w.threat if w.time < w.threat_until else None,
                "moving_dot": w.moving_dot,
                "moving_dot_vel": list(w.moving_dot_vel),
                "light_on": w.light_on,
                "counts": w.object_counts(),
            },
        }
        # Measured tick compute (sense+sim+decode+body+pathways+
        # assembly; excludes WS serialisation/send). Recorded into the
        # shared TickStats that /health reports as last/avg/max.
        tick_ms = (time.perf_counter() - tick_started) * 1000.0
        if self._export_requested == "json":
            payload["session_export"] = self.export_session()
        elif self._export_requested == "csv":
            payload["session_export_csv"] = self.export_csv()
            payload["session_export"] = self.export_session()
        self._export_requested = None
        # Stamp experiment/shuffle JSON payloads with provenance
        # (copies -- cached results are never mutated).
        if isinstance(payload.get("experiment"), dict) and \
                payload["experiment"].get("result") is not None:
            payload["experiment"] = {
                **payload["experiment"],
                "provenance": self.provenance()}
        payload["tick_ms"] = round(tick_ms, 3)
        self.tick_stats.record(tick_ms)
        return payload


def create_app(connections=None, neurons=None, source_label=None,
               normalize="post", ollama_host=None, model=None,
               use_llm=True, llm_provider=None, brain=None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    # Brain selection (Phase 6): default FlyWire; MaleCNS opt-in via
    # brain= / --brain / FLYBRAIN_BRAIN until parity passes.
    spec = resolve_brain(brain, connections, neurons, source_label,
                         root=ROOT)
    conn = load_connectome(spec["connections"], spec["neurons"],
                           source_label=spec["source_label"],
                           normalize=normalize)
    conn.load_report["brain_source"] = spec["brain_source"]
    # LLM_PROVIDER env selects ollama (local default) | inferway
    # (hosted free lane, key from INFERWAY_API_KEY host env only) |
    # none.  Inferway selected without a key -> client None ->
    # honest connectome-only, provider still reported in /health.
    if use_llm:
        client, configured_provider = make_llm_client(
            llm_provider, ollama_host=ollama_host, model=model)
    else:
        client, configured_provider = None, "none"
    app = FastAPI(title="Fly-LLM-Brain connectome bridge")
    # CORS: FRONTEND_ORIGIN (comma-separated) restricts origins when
    # set (set it to the exact Vercel origin in production).  Unset
    # defaults to "*" -- acceptable for this read-only public demo
    # (no auth, no secrets, mutations only move a simulated fly),
    # and documented as such in README/render.yaml.
    origins = [o.strip() for o in
               os.environ.get("FRONTEND_ORIGIN", "").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins or ["*"],
                       allow_methods=["*"], allow_headers=["*"])
    health_cache = {"at": 0.0, "llm": False}
    tick_stats = TickStats()
    # Session resume: a dropped WS (Render/network flap) used to
    # create a FRESH world at spawn on reconnect -- the fly
    # teleported across the meadow. Keep the last disconnected
    # session's world/mode/seq for 5 minutes and adopt it on the
    # next connect. Single-demo tradeoff: a different visitor
    # connecting inside that window inherits the previous world;
    # concurrent sessions are unaffected (last disconnect wins).
    resume_state: dict = {"world": None, "mode": None, "seq": 0,
                          "gf_cut": False, "at": 0.0, "mission": None,
                          "pure_connectome": False,
                          "silenced_ids": set(),
                          "seed": DEFAULT_SEED,
                          "scenario": "free_roam"}
    # Last WS session, for GET /neuron activity (read-only).
    app_state: dict = {"session": None}
    def _precompute_gf():
        key = (spec["brain_source"], 6)
        if key in _GF_RESULT_CACHE or key in _GF_INFLIGHT:
            return
        _GF_INFLIGHT[key] = {"done": 0, "total": 60}
        try:
            result = run_giant_fiber_experiment(
                conn, brain_source=spec["brain_source"],
                trials_per_cell=6,
                progress=lambda d, tot: _GF_INFLIGHT.__setitem__(
                    key, {"done": d, "total": tot}))
            _GF_RESULT_CACHE[key] = result
        except Exception:
            pass  # on-demand run remains available
        finally:
            _GF_INFLIGHT.pop(key, None)
    import threading as _threading
    _threading.Thread(target=_precompute_gf, daemon=True,
                      name="gf-precompute").start()

    @app.get("/health")
    async def health():
        now = time.monotonic()
        if client is not None and now - health_cache["at"] > 10:
            health_cache["llm"] = await asyncio.to_thread(client.available)
            health_cache["at"] = now
        return health_payload(conn, client, health_cache["llm"],
                              normalize=normalize, tick_stats=tick_stats,
                              llm_provider=configured_provider,
                              brain_spec=spec)

    @app.get("/neuron/{neuron_id}")
    async def neuron(neuron_id: str, top_k: int = 12):
        from fastapi.responses import JSONResponse
        session = app_state.get("session")
        activity = session._last_final if session else None
        silenced = session.silenced_ids if session else ()
        try:
            return inspect_neuron(conn, neuron_id,
                                  activity=activity,
                                  silenced_ids=silenced,
                                  top_k=top_k)
        except KeyError:
            return JSONResponse(
                {"error": "unknown_neuron", "id": neuron_id},
                status_code=404)

    @app.get("/neurons/search")
    async def neurons_search(q: str = "", limit: int = 25):
        session = app_state.get("session")
        return search_neurons(
            conn, q,
            activity=session._last_final if session else None,
            silenced_ids=session.silenced_ids if session else (),
            limit=limit)

    @app.get("/session/export")
    async def session_export(format: str = "json"):
        from fastapi.responses import JSONResponse, PlainTextResponse
        session = app_state.get("session")
        if session is None:
            return JSONResponse(
                {"error": "no_live_session",
                 "note": "connect via WS first, or use WS "
                         "export_session"}, status_code=409)
        if format.lower() == "csv":
            return PlainTextResponse(
                session.export_csv(), media_type="text/csv")
        return session.export_session()

    @app.get("/shuffle_bench")
    async def shuffle_bench_get(seeds: int = 20):
        # Cached full result when done; otherwise starts the
        # background bench and returns its status (never blocks
        # on a tens-of-seconds computation).
        seeds = max(2, min(40, int(seeds)))
        cached = _SHUFFLE_RESULT_CACHE.get(
            (spec["brain_source"], seeds))
        if cached is not None:
            return {"status": "done", "result": cached,
                    "provenance": {
                        "brain": spec["brain_source"],
                        "mode": "pure_decode_shuffle_bench",
                        "seed": seeds,
                        "data_hash": data_hash(
                            spec["brain_source"]),
                        "git_sha": git_sha(),
                        "fixed_dt_s": FIXED_DT}}
        return trigger_shuffle_bench(conn, spec["brain_source"],
                                     seeds=seeds)

    @app.post("/shuffle_bench")
    async def shuffle_bench_post(seeds: int = 20):
        return await shuffle_bench_get(seeds=seeds)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        session = Session(conn, client, tick_stats=tick_stats)
        if (resume_state["world"] is not None
                and time.monotonic() - resume_state["at"] < 300):
            session.world = resume_state["world"]
            session.mode = resume_state["mode"] or session.mode
            session.seq = resume_state["seq"]
            session.gf_cut = resume_state["gf_cut"]
            session.pure_connectome = resume_state.get(
                "pure_connectome", False)
            session.silenced_ids = set(resume_state.get(
                "silenced_ids") or ())
            session.seed = resume_state.get("seed", DEFAULT_SEED)
            session.scenario = resume_state.get(
                "scenario", "free_roam")
            if resume_state.get("mission") is not None:
                session.mission = resume_state["mission"]
            resume_state["world"] = None

        async def receiver():
            try:
                while True:
                    msg = await websocket.receive_json()
                    if isinstance(msg, dict) and msg.get("type"):
                        try:
                            session.mutations.put_nowait(msg)
                        except asyncio.QueueFull:
                            pass  # bounded: drop, never block the socket
            except Exception:
                pass

        app_state["session"] = session
        recv_task = asyncio.create_task(receiver())
        try:
            dt = 1.0 / TICK_HZ
            while True:
                started = time.monotonic()
                await websocket.send_json(session.tick(dt))
                elapsed = time.monotonic() - started
                await asyncio.sleep(max(0.0, dt - elapsed))
        except Exception as exc:
            import logging
            logging.getLogger("flybrain.server").warning(
                "ws session ended: %r", exc)
        finally:
            resume_state.update(world=session.world, mode=session.mode,
                                seq=session.seq, gf_cut=session.gf_cut,
                                mission=session.mission,
                                pure_connectome=session.pure_connectome,
                                silenced_ids=set(session.silenced_ids),
                                seed=session.seed,
                                scenario=session.scenario,
                                at=time.monotonic())
            recv_task.cancel()
            if session._llm_task:
                session._llm_task.cancel()
            if session._experiment_task:
                session._experiment_task.cancel()
    return app


def main(argv=None):
    p = argparse.ArgumentParser(prog="flybrain.server")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("PORT", "8000")))
    p.add_argument("--connections", default=None)
    p.add_argument("--neurons", default=None)
    p.add_argument("--source-label", default=None)
    p.add_argument("--brain", choices=["flywire", "malecns"],
                   default=None,
                   help="default flywire; or FLYBRAIN_BRAIN env")
    p.add_argument("--normalize", choices=["post", "sqrt", "none"],
                   default="post")
    p.add_argument("--no-llm", action="store_true",
                   help="connectome-only; LLM reported offline")
    p.add_argument("--llm-provider", choices=["ollama", "inferway", "none"],
                   default=None,
                   help="default: LLM_PROVIDER env, else ollama (local)")
    args = p.parse_args(argv)
    import uvicorn
    app = create_app(args.connections, args.neurons, args.source_label,
                     args.normalize, use_llm=not args.no_llm,
                     llm_provider=args.llm_provider, brain=args.brain)
    uvicorn.run(app, host=args.host, port=args.port)


try:
    app = create_app()
except Exception:  # fastapi not installed: CLI/tests import Session only
    app = None

if __name__ == "__main__":
    main()
