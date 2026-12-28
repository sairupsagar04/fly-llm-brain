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
- Modes: connectome_rate | connectome_spiking (server-side). Evolved
  MLP / reflex modes are browser-local; set_mode for those is acked
  with mode_owner="browser" so the UI can switch source honestly.
- Phase 1 persistent state: rate mode carries the activation vector
  across ticks (fewer steps/tick, since state integrates instead of
  restarting from a=0); spiking mode carries membrane/refractory/
  previous-spike state. Both reset on ``reset`` and on mode change.
  Decoded commands pass an interface low-pass + output deadband
  (decoder.CommandFilter, labelled not-biology in every payload).
  Persistence does NOT fix the measured side-blind turn readout --
  if anything a carried state can settle into the same symmetrical
  attractor; that is Phase 2 decoder calibration, measured honestly
  in README.md, not hidden here.
"""
import argparse, asyncio, os, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .connectome import (channel_coverage, load_connectome,
                         sensory_from_channels, simulate)
from .decoder import CommandFilter, decode_motor, filter_info, pathways_payload
from .llm_provider import make_llm_client
from .spiking import simulate_spiking
from .translator import ReadoutTranslator, ScenarioTranslator
from .world import (COLLISION_CORRECTION_TICKS, COLLISION_DEEP_FRACTION,
                    COLLISION_IMPULSE_MAX, COLLISION_IMPULSE_TAU_S, Food,
                    Obstacle, World, channels_from_sensory, sense, step_body)

ROOT = Path(__file__).resolve().parent.parent
TICK_HZ = 18
# Persistent-state step budgets per tick. Rate: 4 steps x 18 Hz = 72
# integration steps/s carried across ticks (was 12 steps from a=0 every
# tick); steady state is the same fixed point, reached by integration.
# Spiking: 20 x 1 ms steps/tick with carried membrane (was 60 from
# reset, ~115 ms pure-Python on the FlyWire extract -- over budget).
RATE_STEPS_PER_TICK = 4
SPIKING_STEPS_PER_TICK = 20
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
                 "reset_on": ["reset", "mode_change"]},
        "spiking": {"carried": "membrane+refractory+prev_spikes",
                    "steps_per_tick": SPIKING_STEPS_PER_TICK,
                    "reset_on": ["reset", "mode_change"],
                    "readout_window": "per_tick_spike_counts"},
        "note": "Persistence integrates state across ticks; it does not "
                "calibrate the decoder or fix side-blind turn "
                "(Phase 2). See README sensitivity table.",
    }


def health_payload(conn, client, llm_available, normalize="post",
                   tick_stats: TickStats | None = None,
                   llm_provider: str | None = None) -> dict:
    """Full /health body. Pure function so tests need no FastAPI."""
    warnings = load_warnings(conn)
    return {
        "status": "ok",
        "server_time": server_time(),
        "tick_ms": (tick_stats.snapshot() if tick_stats is not None
                    else TickStats().snapshot()),
        "load_warnings": warnings,
        "decoder_filter": filter_info(),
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
            "license": ("CC BY-NC 4.0 -- FlyWire Consortium, "
                        "non-commercial use only; see DATA_LICENSE.md"
                        if "FlyWire" in conn.source_label else None),
            "attribution": ("FlyWire FAFB v783 (Dorkenwald et al. "
                            "2024; Schlegel et al. 2024 annotations)"
                            if "FlyWire" in conn.source_label else None),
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
                "host": client.host if client else None},
        "ollama": {"available": bool(client and llm_available),
                   "model": client.model if client else None,
                   "host": client.host if client else None},
        "llm_status": "connected" if client and llm_available
                      else "connectome-only",
        "tick_hz": TICK_HZ,
        "modes": ["connectome_rate", "connectome_spiking"],
    }


class Session:
    """One browser connection's world + connectome steering state."""

    def __init__(self, conn, client,
                 tick_stats: TickStats | None = None):
        self.conn = conn
        self.client = client
        self.world = World.fresh()
        self.mode = "connectome_rate"
        self.paused = False
        # Phase 0/1 instrumentation + persistent brain state. ``seq``
        # is per-session and monotonic for the session's whole life --
        # deliberately NOT reset by the reset mutation, so a client
        # interpolation buffer can never see sequence go backwards.
        self.seq = 0
        self.tick_stats = tick_stats if tick_stats is not None else TickStats()
        self._activation: list | None = None   # rate-mode carried state
        self._spike_state = None               # spiking carried state
        self._command_filter = CommandFilter()
        self.mutations: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.llm = {"status": "offline" if client is None else "idle",
                    "prompt_summary": "", "sensory_injection": {},
                    "interpreted_intent": "", "active_neurons": [],
                    "reasoning": "", "latency_ms": 0,
                    "provenance": "none"}
        self._llm_task: asyncio.Task | None = None
        self._last_llm_at = 0.0
        self._prev_state = "CRUISING"
        self.scenario_channels: dict = {}

    def _reset_brain_state(self):
        """Drop carried connectome + filter state (reset / mode change)."""
        self._activation = None
        self._spike_state = None
        self._command_filter.reset()

    # ---- mutations (applied only from tick loop) ----
    def apply(self, msg: dict):
        t = msg.get("type")
        w = self.world
        pos = msg.get("pos") or [0, 0, 0]
        x, z = float(pos[0]), float(pos[2])
        from .world import terrain_height
        if t == "place_food":
            w.next_id += 1
            w.foods = (w.foods + [Food(w.next_id,
                        [x, terrain_height(x, z) + 0.32, z])])[-6:]
        elif t == "place_obstacle":
            kind = str(msg.get("kind", "rock"))
            dims = {"rock": (0.55, 0.55), "bush": (0.65, 0.9),
                    "post": (0.11, 1.2), "branch": (0.45, 0.3),
                    "flower": (0.25, 0.5)}
            radius, height = dims.get(kind, dims["rock"])
            w.next_id += 1
            w.obstacles.append(Obstacle(w.next_id,
                                 [x, terrain_height(x, z), z], radius, height, kind))
        elif t == "remove_obstacle":
            w.obstacles = w.obstacles[:-1]
        elif t == "spawn_threat":
            at = msg.get("pos")
            if at:
                w.threat = [float(at[0]), float(at[1]), float(at[2])]
            else:
                import math
                w.threat = [w.pos[0] + math.sin(w.heading) * 2.6,
                            w.pos[1] + 0.5,
                            w.pos[2] - math.cos(w.heading) * 2.6]
            w.threat_until = w.time + 3.2
        elif t == "set_light":
            w.light_on = bool(msg.get("on", True))
        elif t == "pause":
            self.paused = bool(msg.get("paused", True))
        elif t == "reset":
            keep = (w.obstacles, w.foods, w.light_on)
            self.world = World.fresh()
            self.world.obstacles, self.world.foods, self.world.light_on = keep
            self.scenario_channels = {}
            self._reset_brain_state()  # seq intentionally keeps counting
        elif t == "set_mode":
            mode = str(msg.get("mode", ""))
            if mode in ("connectome_rate", "connectome_spiking") \
                    and mode != self.mode:
                self.mode = mode
                self._reset_brain_state()
        elif t in ("run_scenario", "explain"):
            self.trigger_llm(str(msg.get("scenario", "")).strip()
                             or "Explain the fly's current state.")

    def trigger_llm(self, scenario: str):
        """Event-driven LLM: background task, never in the tick loop."""
        if self.client is None:
            self.llm = {**self.llm, "status": "offline"}
            return
        if self._llm_task and not self._llm_task.done():
            return  # one at a time; bounded, no pile-up
        self._last_llm_at = time.monotonic()
        self.llm = {**self.llm, "status": "pending",
                    "prompt_summary": scenario}
        self._llm_task = asyncio.create_task(self._run_llm(scenario))

    async def _run_llm(self, scenario: str):
        started = time.monotonic()
        try:
            reading = await asyncio.to_thread(
                ScenarioTranslator(self.client).translate, scenario)
            # scenario sensory bias rides the next ticks (decays in tick())
            self.scenario_channels = {
                "vision_center": reading.modalities.get("vision", 0.0),
                "looming": reading.modalities.get("vision", 0.0) * 0.8,
                "odor_left": reading.modalities.get("olfaction", 0.0),
                "odor_right": reading.modalities.get("olfaction", 0.0),
                "gustatory": reading.modalities.get("gustatory", 0.0),
                "mechanosensory": reading.modalities.get("mechanosensory", 0.0),
            }
            sensory_now = sense(self.world)
            text, prov = await asyncio.to_thread(
                ReadoutTranslator(self.client).translate,
                scenario, reading.modalities, self._last_motor)
            offline = prov.endswith("_not_llm") and \
                reading.provenance.endswith("_not_llm")
            self.llm = {
                "status": "offline" if offline else "ok",
                "prompt_summary": scenario,
                "sensory_injection": {k: round(v, 3) for k, v in
                                      reading.modalities.items() if v > 0},
                "interpreted_intent": text,
                "active_neurons": self.llm.get("active_neurons", []),
                "reasoning": text,
                "latency_ms": int((time.monotonic() - started) * 1000),
                "provenance": f"{reading.provenance} / {prov}",
            }
        except Exception as exc:  # LLM failure never kills the sim
            self.llm = {**self.llm, "status": "offline",
                        "provenance": f"error:{exc.__class__.__name__}"}

    _last_motor: dict = {}

    def tick(self, dt: float) -> dict:
        tick_started = time.perf_counter()
        while not self.mutations.empty():
            self.apply(self.mutations.get_nowait())
        w = self.world
        sensory = sense(w)
        channels = channels_from_sensory(sensory)
        for k, v in self.scenario_channels.items():
            channels[k] = max(channels.get(k, 0.0), v)
        self.scenario_channels = {k: v * 0.92 for k, v in
                                  self.scenario_channels.items() if v > 0.02}
        inj = sensory_from_channels(self.conn, channels)
        # Persistent connectome state (Phase 1): carry activation /
        # membrane across ticks with fewer steps per tick. First tick
        # after construction/reset/mode-change starts from rest and is
        # labelled state_carried=False in the payload.
        if self.mode == "connectome_spiking":
            state_carried = self._spike_state is not None
            sim = simulate_spiking(self.conn, inj,
                                   steps=SPIKING_STEPS_PER_TICK,
                                   state=self._spike_state)
            self._spike_state = sim.state
            steps_per_tick = SPIKING_STEPS_PER_TICK
        else:
            state_carried = self._activation is not None
            try:
                from .fast import simulate_fast
                sim = simulate_fast(self.conn, inj,
                                    steps=RATE_STEPS_PER_TICK,
                                    initial=self._activation)
            except RuntimeError:
                sim = simulate(self.conn, inj, steps=RATE_STEPS_PER_TICK,
                               initial=self._activation)
            self._activation = list(sim.final)
            steps_per_tick = RATE_STEPS_PER_TICK
        motor_raw = sim.motor_readout(self.conn)
        self._last_motor = motor_raw
        commands_raw = decode_motor(motor_raw)
        # Interface low-pass + output deadband (not biology, not
        # calibration); raw commands ride the payload for audit.
        commands = self._command_filter.update(commands_raw, dt)
        if not self.paused:
            state = step_body(w, commands, sensory, dt)
        else:
            state = w.state
        if (self._prev_state, state) in MAJOR_TRANSITIONS and \
                time.monotonic() - self._last_llm_at > 20:
            self.trigger_llm(f"State changed {self._prev_state} -> {state}; "
                             f"looming={sensory['looming']:.2f}")
        self._prev_state = state
        pathways = pathways_payload(self.conn, sim)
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
            "sensory": {k: (v if isinstance(v, list) else round(v, 4))
                        for k, v in sensory.items()},
            "motor": {k: round(commands[k], 4) for k in
                      ("left_turn", "right_turn", "thrust", "escape",
                       "climb", "dive", "pitch")},
            "motor_raw": {k: round(v, 4) for k, v in motor_raw.items()},
            "commands": {k: round(commands[k], 4) for k in
                         ("turn", "thrust_signed", "escape", "climb")},
            "commands_raw": {k: round(commands_raw[k], 4) for k in
                             ("turn", "thrust_signed", "escape", "climb")},
            "decoder_filter": filter_info(),
            "brain_state": {
                "persistent": True,
                "state_carried": state_carried,
                "steps_per_tick": steps_per_tick,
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
                "foods": [{"id": f.id, "pos": f.pos} for f in w.foods],
                "threat": w.threat if w.time < w.threat_until else None,
                "light_on": w.light_on,
            },
        }
        # Measured tick compute (sense+sim+decode+body+pathways+
        # assembly; excludes WS serialisation/send). Recorded into the
        # shared TickStats that /health reports as last/avg/max.
        tick_ms = (time.perf_counter() - tick_started) * 1000.0
        payload["tick_ms"] = round(tick_ms, 3)
        self.tick_stats.record(tick_ms)
        return payload


def create_app(connections=None, neurons=None, source_label=None,
               normalize="post", ollama_host=None, model=None,
               use_llm=True, llm_provider=None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    # Default brain: the real FlyWire FAFB v783 subcircuit extract
    # (data-flywire/, CC BY-NC 4.0) when present; the labelled
    # synthetic sample (data/) is the fallback / --connections override.
    flywire = ROOT / "data-flywire"
    use_flywire = connections is None and (flywire / "connections.csv").exists()
    conn = load_connectome(
        connections or str(flywire / "connections.csv" if use_flywire
                           else ROOT / "data/connections.csv"),
        neurons or str(flywire / "neurons.json" if use_flywire
                       else ROOT / "data/neurons.json"),
        source_label=source_label or (
            "FlyWire FAFB v783 subcircuit (CC BY-NC 4.0)" if use_flywire
            else "SYNTHETIC SAMPLE (not FlyWire)"),
        normalize=normalize)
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

    @app.get("/health")
    async def health():
        now = time.monotonic()
        if client is not None and now - health_cache["at"] > 10:
            health_cache["llm"] = await asyncio.to_thread(client.available)
            health_cache["at"] = now
        return health_payload(conn, client, health_cache["llm"],
                              normalize=normalize, tick_stats=tick_stats,
                              llm_provider=configured_provider)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        session = Session(conn, client, tick_stats=tick_stats)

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
            recv_task.cancel()
            if session._llm_task:
                session._llm_task.cancel()
    return app


def main(argv=None):
    p = argparse.ArgumentParser(prog="flybrain.server")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("PORT", "8000")))
    p.add_argument("--connections", default=None)
    p.add_argument("--neurons", default=None)
    p.add_argument("--source-label", default=None)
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
                     llm_provider=args.llm_provider)
    uvicorn.run(app, host=args.host, port=args.port)


try:
    app = create_app()
except Exception:  # fastapi not installed: CLI/tests import Session only
    app = None

if __name__ == "__main__":
    main()
