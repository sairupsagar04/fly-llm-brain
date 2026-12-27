import asyncio, json, unittest
from pathlib import Path
from flybrain.connectome import (channel_coverage, load_connectome, simulate,
                                 sensory_from_channels)
from flybrain.decoder import decode_motor, pathways_payload
from flybrain.world import World, sense

ROOT = Path(__file__).resolve().parent.parent

def sample(normalize="post"):
    return load_connectome(ROOT / "data/connections.csv",
                           ROOT / "data/neurons.json",
                           source_label="SYNTHETIC", normalize=normalize)

def readout(conn, channels):
    return simulate(conn, sensory_from_channels(conn, channels)).motor_readout(conn)

class TestBilateralEI(unittest.TestCase):
    def test_dedicated_channels_and_signs(self):
        c = sample()
        self.assertTrue(all(v == "dedicated"
                            for v in channel_coverage(c).values()))
        self.assertEqual(c.load_report["sign_counts"]["unknown"], 0)
        self.assertGreater(c.load_report["sign_counts"]["inhibitory"], 0)
        self.assertEqual(c.load_report["mixed_sign_pre_neurons"], 0)  # Dale

    def test_looming_escape_inhibits_stop(self):
        m = readout(sample(), {"looming": 0.95})
        self.assertGreater(m["escape_jump"], 0.5)
        self.assertLess(m["stop"], 0)  # inhibited, not co-firing

    def test_vision_left_turns_right_and_vice_versa(self):
        c = sample()
        left = decode_motor(readout(c, {"vision_left": 0.95}))
        right = decode_motor(readout(c, {"vision_right": 0.95}))
        self.assertGreater(left["turn"], 0.3)
        self.assertLess(right["turn"], -0.3)

    def test_odor_left_turns_left(self):
        d = decode_motor(readout(sample(), {"odor_left": 0.95}))
        self.assertLess(d["turn"], -0.3)

    def test_decoder_opponent_math(self):
        d = decode_motor({"turn_right": 0.8, "turn_left": 0.2,
                          "flight": 0.9, "stop": 0.1, "escape_jump": 0.7})
        self.assertAlmostEqual(d["turn"], 0.6)
        self.assertAlmostEqual(d["thrust_signed"], 0.8)
        self.assertAlmostEqual(d["escape"], 0.7)
        self.assertEqual(decode_motor({})["turn"], 0.0)  # nothing invented

    def test_normalize_options(self):
        for mode in ("post", "sqrt", "none"):
            c = sample(mode)
            self.assertEqual(c.load_report["normalize"], mode)
            m = readout(c, {"looming": 0.95})
            self.assertTrue(all(-1 <= v <= 1 for v in m.values()))
        with self.assertRaises(ValueError):
            sample("bogus")

    def test_pathways_payload_real_edges(self):
        c = sample()
        sim = simulate(c, sensory_from_channels(c, {"looming": 0.95}))
        p = pathways_payload(c, sim)
        self.assertTrue(p["edges"] and p["nodes"])
        self.assertTrue(any(e["sign"] == -1 for e in p["edges"]))
        json.dumps(p)

    def test_fast_matches_stdlib_when_scipy_present(self):
        try:
            from flybrain.fast import simulate_fast
        except Exception:
            self.skipTest("scipy path unavailable")
        c = sample()
        inj = sensory_from_channels(c, {"vision_left": 0.9, "odor_right": 0.5})
        try:
            fast = simulate_fast(c, inj)
        except RuntimeError:
            self.skipTest("scipy not installed")
        slow = simulate(c, inj)
        for a, b in zip(fast.final, slow.final):
            self.assertAlmostEqual(a, b, places=9)

class TestWorldSense(unittest.TestCase):
    def test_threat_bearing_side(self):
        w = World.fresh()
        w.threat = [2.0, 1.6, 3.0]  # ahead-right of start (heading 0.3)
        w.threat_until = 10
        s = sense(w)
        self.assertGreater(s["looming"], 0)
        self.assertGreater(s["vision_right"], s["vision_left"])

class TestServerSession(unittest.TestCase):
    def test_tick_mutations_and_offline_llm(self):
        from flybrain.server import Session
        s = Session(sample(), None)  # no LLM client
        p = s.tick(1 / 18)
        self.assertEqual(p["llm"]["status"], "offline")
        self.assertIn("pathways", p)
        s.mutations.put_nowait({"type": "place_food", "pos": [1, 0, 2]})
        s.mutations.put_nowait({"type": "set_light", "on": False})
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_spiking"})
        p = s.tick(1 / 18)
        self.assertEqual(len(p["world"]["foods"]), 3)
        self.assertFalse(p["world"]["light_on"])
        self.assertEqual(p["mode"], "connectome_spiking")
        json.dumps(p)

    def test_llm_trigger_never_blocks_tick(self):
        from flybrain.server import Session
        class SlowClient:
            model = "fake:3b"; host = "http://localhost:11434"
            def generate(self, prompt):
                import time; time.sleep(0.4)
                return '{"sensory":[{"modality":"vision","intensity":0.9,"confidence":0.8}]}'
        async def run():
            s = Session(sample(), SlowClient())
            s.trigger_llm("looming shadow")
            p = s.tick(1 / 18)  # must return immediately, status pending
            self.assertEqual(p["llm"]["status"], "pending")
            await asyncio.wait_for(s._llm_task, timeout=5)
            self.assertEqual(s.llm["status"], "ok")
            self.assertGreater(s.llm["latency_ms"], 0)
        asyncio.run(run())

    def test_fastapi_health_and_ws_when_installed(self):
        try:
            from fastapi.testclient import TestClient
            from flybrain.server import create_app
        except ImportError:
            self.skipTest("fastapi not installed (requirements-server.txt)")
        with TestClient(create_app(use_llm=False)) as c:
            h = c.get("/health").json()
            self.assertEqual(h["llm_status"], "connectome-only")
            self.assertGreater(h["connectome"]["sign_counts"]["inhibitory"], 0)
            with c.websocket_connect("/ws") as ws:
                p = ws.receive_json()
                self.assertEqual(p["llm"]["status"], "offline")
                ws.send_json({"type": "spawn_threat"})
                for _ in range(10):
                    p = ws.receive_json()
                self.assertIn(p["state"],
                              ("EVADING", "FORAGING", "AVOIDING", "CRUISING"))

if __name__ == "__main__":
    unittest.main()
