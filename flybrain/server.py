"""FastAPI + bidirectional WebSocket bridge: browser <-> connectome.

Run:  pip install -r requirements-server.txt
      python3 -m flybrain.server            # http://localhost:8000
      uvicorn flybrain.server:app --port 8000

Contract:
- GET /health -> {status, connectome:{...}, ollama:{available,model},
  llm_status}  (ollama probe is cached 10s, never blocks ticks)
- WS /ws: server streams TickPayload at ~18 Hz; client sends mutation
  messages {type: place_food|place_obstacle|spawn_threat|set_light|
  run_scenario|explain|set_mode|pause|reset, ...}. Mutations go through
  a bounded asyncio.Queue and are applied by the tick loop only -- no
  concurrent mutation of world state.
- LLM is strictly async/event-driven: run_scenario / explain / major
  state transition spawn a background task (translator in a thread);
  the tick loop never waits on Ollama. Latest result rides subsequent
  ticks. If Ollama is unreachable, llm.status="offline" and the UI
  shows "LLM offline -- connectome running directly" (no fake text).
- Modes: connectome_rate | connectome_spiking (server-side). Evolved
  MLP / reflex modes are browser-local; set_mode for those is acked
  with mode_owner="browser" so the UI can switch source honestly.
"""
import argparse, asyncio, os, time
from pathlib import Path

from .connectome import (channel_coverage, load_connectome,
                         sensory_from_channels, simulate)
from .decoder import decode_motor, pathways_payload
from .ollama_client import OllamaClient
from .spiking import simulate_spiking
from .translator import ReadoutTranslator, ScenarioTranslator
from .world import Food, Obstacle, World, channels_from_sensory, sense, step_body

ROOT = Path(__file__).resolve().parent.parent
TICK_HZ = 18
MAJOR_TRANSITIONS = {("FORAGING", "EVADING"), ("CRUISING", "EVADING"),
                     ("AVOIDING", "EVADING")}


class Session:
    """One browser connection's world + connectome steering state."""

    def __init__(self, conn, client: OllamaClient | None):
        self.conn = conn
        self.client = client
        self.world = World.fresh()
        self.mode = "connectome_rate"
        self.paused = False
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
        elif t == "set_mode":
            mode = str(msg.get("mode", ""))
            if mode in ("connectome_rate", "connectome_spiking"):
                self.mode = mode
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
        if self.mode == "connectome_spiking":
            sim = simulate_spiking(self.conn, inj, steps=60)
        else:
            try:
                from .fast import simulate_fast
                sim = simulate_fast(self.conn, inj, steps=12)
            except RuntimeError:
                sim = simulate(self.conn, inj, steps=12)
        motor_raw = sim.motor_readout(self.conn)
        self._last_motor = motor_raw
        commands = decode_motor(motor_raw)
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
        return {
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


def create_app(connections=None, neurons=None, source_label=None,
               normalize="post", ollama_host=None, model=None,
               use_llm=True):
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
    client = OllamaClient(ollama_host or os.environ.get(
        "OLLAMA_HOST", "http://localhost:11434"),
        model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")) \
        if use_llm else None
    app = FastAPI(title="Fly-LLM-Brain connectome bridge")
    app.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["*"], allow_headers=["*"])
    health_cache = {"at": 0.0, "ollama": False}

    @app.get("/health")
    async def health():
        now = time.monotonic()
        if client is not None and now - health_cache["at"] > 10:
            health_cache["ollama"] = await asyncio.to_thread(client.available)
            health_cache["at"] = now
        return {
            "status": "ok",
            "connectome": {
                "source_label": conn.source_label, "neurons": conn.n,
                "edges": conn.edges, "normalize": normalize,
                "sign_counts": conn.load_report.get("sign_counts"),
                "channel_coverage": channel_coverage(conn),
                "license": ("CC BY-NC 4.0 -- FlyWire Consortium, "
                            "non-commercial use only; see DATA_LICENSE.md"
                            if "FlyWire" in conn.source_label else None),
                "attribution": ("FlyWire FAFB v783 (Dorkenwald et al. "
                                "2024; Schlegel et al. 2024 annotations)"
                                if "FlyWire" in conn.source_label else None),
            },
            "ollama": {"available": bool(client and health_cache["ollama"]),
                       "model": client.model if client else None,
                       "host": client.host if client else None},
            "llm_status": "connected" if client and health_cache["ollama"]
                          else "connectome-only",
            "tick_hz": TICK_HZ,
            "modes": ["connectome_rate", "connectome_spiking"],
        }

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        session = Session(conn, client)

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
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--connections", default=None)
    p.add_argument("--neurons", default=None)
    p.add_argument("--source-label", default=None)
    p.add_argument("--normalize", choices=["post", "sqrt", "none"],
                   default="post")
    p.add_argument("--no-llm", action="store_true",
                   help="connectome-only; LLM reported offline")
    args = p.parse_args(argv)
    import uvicorn
    app = create_app(args.connections, args.neurons, args.source_label,
                     args.normalize, use_llm=not args.no_llm)
    uvicorn.run(app, host=args.host, port=args.port)


try:
    app = create_app()
except Exception:  # fastapi not installed: CLI/tests import Session only
    app = None

if __name__ == "__main__":
    main()
