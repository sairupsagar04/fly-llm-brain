"""Fix 1 / Phase 2 causality acceptance tests (2026-12-28).

Deterministic, on the shipped FlyWire FAFB v783 extract. Protocol
mirrors the live bridge: persistent state, 4 rate steps/tick (20 LIF
steps/tick spiking), inhibitory_gain 0.6 E/I calibration, population-
mean decoder + labelled bilateral interface term, CommandFilter at
18 Hz. Numbers asserted here are the measured after-table in
README.md; the before-table (side-blind odor turn +0.025/+0.035,
looming escape 0.026) is pinned by tests/test_phase01.py.

Honesty invariant under test: the connectome turn component for
odor is STILL right-biased on both sides -- the sign flip comes from
the labelled interface term, and the payload breakdown must say so.
"""
import json
import math
import unittest
from pathlib import Path

from flybrain.connectome import load_connectome, sensory_from_channels, simulate
from flybrain.decoder import (INTERFACE_KIND, RATE_INHIBITORY_GAIN,
                              SPIKING_INHIBITORY_GAIN, CommandFilter,
                              calibration_info, decode_calibrated)
from flybrain.server import Session, health_payload
from flybrain.spiking import simulate_spiking
from flybrain.world import PLACED_OBSTACLE_DIMS

ROOT = Path(__file__).resolve().parent.parent
DT = 1 / 18
CRUISE = {"vision_center": 0.255}  # light-derived tonic drive in cruise
LOOMING_WORLD = {"vision_center": 0.255, "vision_left": 0.8,
                 "vision_right": 0.8, "looming": 1.0,
                 "mechanosensory": 0.5}  # channels_from_sensory at threat


def flywire():
    return load_connectome(
        ROOT / "data-flywire/connections.csv",
        ROOT / "data-flywire/neurons.json",
        source_label="FlyWire FAFB v783 subcircuit (CC BY-NC 4.0)")


def run_rate_tick(conn, channels, activation):
    inj = sensory_from_channels(conn, channels)
    try:
        from flybrain.fast import simulate_fast
        sim = simulate_fast(conn, inj, steps=4, initial=activation,
                            inhibitory_gain=RATE_INHIBITORY_GAIN)
    except RuntimeError:
        sim = simulate(conn, inj, steps=4, initial=activation,
                       inhibitory_gain=RATE_INHIBITORY_GAIN)
    return sim, list(sim.final)


class CausalityBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = flywire()

    def steady_rate(self, channels, ticks=30):
        """Filtered + raw commands after `ticks` persistent rate ticks."""
        activation, filt = None, CommandFilter()
        for _ in range(ticks):
            sim, activation = run_rate_tick(self.conn, channels, activation)
            raw = decode_calibrated(
                sim.motor_population_readout(self.conn), channels)
            filtered = filt.update(raw, DT)
        return filtered, raw, sim


class TestLoaderSideAndPopulation(CausalityBase):
    def test_side_preserved_through_loader(self):
        counts = self.conn.load_report["side_counts"]
        self.assertEqual(counts, {"left": 724, "right": 720, "center": 3})
        sides = self.conn.load_report["motor_action_sides"]
        self.assertEqual(sides["turn_left:left"], 2)
        self.assertEqual(sides["turn_right:right"], 2)
        self.assertEqual(sides["escape_jump:left"], 1)
        self.assertEqual(sides["escape_jump:right"], 1)
        self.assertTrue(all(n.side in ("left", "right", "center")
                            for n in self.conn.neurons))

    def test_population_mean_vs_max_audit(self):
        _f, _r, sim = self.steady_rate(CRUISE)
        pop = sim.motor_population_readout(self.conn)
        mx = sim.motor_readout(self.conn)
        # 141-neuron flight pool: mean is far below the hottest neuron.
        self.assertLess(pop["flight"], 0.05)
        self.assertGreater(mx["flight"], 0.2)
        by_side = sim.motor_population_by_side(self.conn)
        self.assertIn("flight:left", by_side)
        self.assertIn("flight:right", by_side)
        self.assertIn("escape_jump:left", by_side)

    def test_calibration_info_labelling(self):
        info = calibration_info()
        self.assertIn("not_biology", info["kind"])
        self.assertEqual(info["bilateral_kind"], INTERFACE_KIND)
        self.assertEqual(info["ei_balance"]["rate_inhibitory_gain"], 0.6)
        self.assertEqual(info["ei_balance"]["spiking_inhibitory_gain"], 0.6)
        for key in ("gains", "bilateral_coefficients", "note"):
            self.assertIn(key, info)
        health = health_payload(self.conn, None, False)
        self.assertEqual(health["decoder_calibration"], info)
        json.dumps(health)


class TestChannelCausalityRate(CausalityBase):
    def test_odor_side_opposite_sign_turn(self):
        left, raw_left, _ = self.steady_rate(
            {**CRUISE, "odor_left": 1.0})
        right, raw_right, _ = self.steady_rate(
            {**CRUISE, "odor_right": 1.0})
        self.assertLess(left["turn"], -0.15)    # measured -0.427
        self.assertGreater(right["turn"], 0.15)  # measured +0.533
        # Honesty: connectome component alone is still right-biased
        # on BOTH sides; the labelled interface term flips the sign.
        for raw in (raw_left, raw_right):
            comp = raw["components"]
            self.assertEqual(comp["kind"], INTERFACE_KIND)
            self.assertGreater(comp["turn"]["connectome"], 0)
            self.assertAlmostEqual(
                comp["turn"]["connectome"]
                + comp["turn"]["interface_total"],
                comp["turn"]["pre_clamp_total"], places=9)
        self.assertLess(
            raw_left["components"]["turn"]["interface_odor"], -0.4)
        self.assertGreater(
            raw_right["components"]["turn"]["interface_odor"], 0.4)

    def test_vision_obstacle_turns_away(self):
        left, _r, _s = self.steady_rate({**CRUISE, "vision_left": 1.0})
        right, _r, _s = self.steady_rate({**CRUISE, "vision_right": 1.0})
        self.assertGreater(left["turn"], 0.15)   # obstacle left -> right
        self.assertLess(right["turn"], -0.15)    # obstacle right -> left

    def test_cruise_quiet(self):
        filt, _raw, _sim = self.steady_rate(CRUISE)
        self.assertLess(abs(filt["turn"]), 0.08)   # measured -0.006
        self.assertLess(filt["escape"], 0.05)      # measured 0.0

    def test_looming_escape_steady_and_components(self):
        filt, raw, _sim = self.steady_rate(LOOMING_WORLD)
        self.assertGreater(filt["escape"], 0.3)    # measured 0.884
        comp = raw["components"]["escape"]
        # Connectome escape ~0.334 after the 2026-12-31 gain
        # rebalance (escape gain 5 -> 7); the labelled looming
        # interface term still carries the majority.
        self.assertGreater(comp["connectome"], 0.25)
        self.assertLess(comp["connectome"], 0.45)
        self.assertAlmostEqual(comp["interface_looming"], 0.55)
        self.assertAlmostEqual(
            comp["connectome"] + comp["interface_total"],
            comp["pre_clamp_total"], places=9)

    def test_looming_escape_within_4_ticks_rate(self):
        activation, filt = None, CommandFilter()
        for _ in range(30):  # warm cruise state + filter
            sim, activation = run_rate_tick(self.conn, CRUISE, activation)
            filt.update(decode_calibrated(
                sim.motor_population_readout(self.conn), CRUISE), DT)
        escapes = []
        for _ in range(4):
            sim, activation = run_rate_tick(
                self.conn, LOOMING_WORLD, activation)
            escapes.append(filt.update(decode_calibrated(
                sim.motor_population_readout(self.conn),
                LOOMING_WORLD), DT)["escape"])
        # Measured: [0.488, 0.690, 0.761, 0.781] -- tick 1 already.
        self.assertTrue(any(e > 0.3 for e in escapes),
                        f"escape never cleared 0.3 in 4 ticks: {escapes}")


class TestSpikingCausality(CausalityBase):
    def escape_indices(self):
        return [self.conn.index[n.id] for n in self.conn.by_role("motor")
                if n.action == "escape_jump"]

    def run_spiking(self, channels, ticks, inhibitory_gain, state=None,
                    filt=None):
        inj = sensory_from_channels(self.conn, channels)
        escapes, spike_totals = [], [0, 0]
        for _ in range(ticks):
            sim = simulate_spiking(
                self.conn, inj, steps=20, state=state,
                inhibitory_gain=inhibitory_gain)
            state = sim.state
            for i, idx in enumerate(self.escape_indices()):
                spike_totals[i] += sim.spike_counts[idx]
            if filt is not None:
                escapes.append(filt.update(decode_calibrated(
                    sim.motor_population_readout(self.conn),
                    channels), DT)["escape"])
        return state, escapes, spike_totals

    def test_dnp01_spikes_only_with_ei_calibration(self):
        # Defaults (inhibitory_gain=1.0): DNp01 never spikes, even
        # under full looming -- the measured pre-Fix-1 behaviour.
        _s, _e, spikes = self.run_spiking(LOOMING_WORLD, 10, 1.0)
        self.assertEqual(spikes, [0, 0])
        # Calibrated 0.6: DNp01-left spikes under looming...
        _s, _e, spikes = self.run_spiking(
            LOOMING_WORLD, 10, SPIKING_INHIBITORY_GAIN)
        self.assertGreater(spikes[0], 0)
        # ...and never in cruise.
        _s, _e, spikes = self.run_spiking(
            CRUISE, 10, SPIKING_INHIBITORY_GAIN)
        self.assertEqual(spikes, [0, 0])

    def test_looming_escape_within_4_ticks_spiking(self):
        filt = CommandFilter()
        state, _e, _sp = self.run_spiking(
            CRUISE, 10, SPIKING_INHIBITORY_GAIN, filt=filt)
        _state, escapes, _sp = self.run_spiking(
            LOOMING_WORLD, 4, SPIKING_INHIBITORY_GAIN,
            state=state, filt=filt)
        # Measured: [0.390, 0.503, 0.832, 0.927]. The interface
        # looming term guarantees the first ticks; DNp01 spikes
        # (previous test) add the connectome component on top.
        self.assertTrue(any(e > 0.3 for e in escapes),
                        f"escape never cleared 0.3 in 4 ticks: {escapes}")


class TestWorldCausality(CausalityBase):
    def session_cleared(self):
        s = Session(self.conn, None)
        s.mutations.put_nowait({"type": "clear_objects"})
        p = s.tick(DT)
        self.assertEqual(p["world"]["counts"],
                         {"foods": 0, "obstacles": 0, "threat": 0,
                          "total": 0})
        return s

    def ahead(self, s, dist, bearing_off=0.0):
        w = s.world
        b = w.heading + bearing_off
        return [w.pos[0] + math.sin(b) * dist, 0,
                w.pos[2] - math.cos(b) * dist]

    def test_placed_food_biases_heading_toward_food(self):
        for side, off in (("left", -0.6), ("right", 0.6)):
            s = self.session_cleared()
            pos = self.ahead(s, 3.5, off)
            s.mutations.put_nowait({"type": "place_food", "pos": pos})

            def heading_error():
                w = s.world
                bearing = math.atan2(pos[0] - w.pos[0],
                                     -(pos[2] - w.pos[2]))
                return (bearing - w.heading + math.pi) % (2 * math.pi) \
                    - math.pi

            err0 = heading_error()
            self.assertAlmostEqual(abs(err0), 0.6, delta=0.05)
            errors, turns = [err0], []
            for _ in range(54):  # ~3 s at 18 Hz
                p = s.tick(DT)
                errors.append(heading_error())
                turns.append(p["commands"]["turn"])
            # Turn sign toward the food from the first ticks, and
            # heading error shrinks materially within 3 s
            # (measured min |err|: left 0.337, right 0.004).
            self.assertEqual(math.copysign(1, turns[4]),
                             math.copysign(1, off), f"{side} turn sign")
            self.assertLess(min(abs(e) for e in errors),
                            abs(err0) - 0.2,
                            f"{side}: heading error {err0:.3f} -> "
                            f"min {min(abs(e) for e in errors):.3f}")
            self.assertEqual(p["world"]["counts"]["foods"], 1)
            self.assertTrue(any(e["type"] == "place_food"
                                for e in p["events"]))

    def test_placed_obstacle_ahead_sensed_and_turns_away(self):
        s = self.session_cleared()
        pos = self.ahead(s, 2.0)
        s.mutations.put_nowait({"type": "place_obstacle", "pos": pos,
                                "kind": "branch"})
        heading0 = s.world.heading
        payloads = [s.tick(DT) for _ in range(36)]  # 2 s
        first = payloads[0]
        # Branch dims reach the flight band (was r=0.45 h=0.3, PROX 0).
        obstacle = first["world"]["obstacles"][0]
        self.assertEqual((obstacle["radius"], obstacle["height"]),
                         PLACED_OBSTACLE_DIMS["branch"])
        self.assertGreater(first["sensory"]["prox"], 0.3)  # measured 0.75
        self.assertGreater(first["sensory"]["vision_center"], 0.3)
        self.assertEqual(first["state"], "AVOIDING")
        # Dead-ahead tie-break turns right (labelled interface term);
        # heading measurably changes away over 2 s (measured +0.173).
        self.assertGreater(payloads[4]["commands"]["turn"], 0.05)
        self.assertGreater(s.world.heading - heading0, 0.05)
        self.assertTrue(any(e["type"] == "place_obstacle"
                            for e in first["events"]))

    def test_spawn_threat_looming_escape_evading(self):
        s = self.session_cleared()
        for _ in range(10):
            s.tick(DT)
        s.mutations.put_nowait({"type": "spawn_threat"})
        payloads = [s.tick(DT) for _ in range(6)]
        self.assertGreater(payloads[0]["sensory"]["looming"], 0.3)
        self.assertTrue(any(p["commands"]["escape"] > 0.3
                            for p in payloads[:4]),
                        [p["commands"]["escape"] for p in payloads])
        self.assertIn("EVADING", [p["state"] for p in payloads])
        self.assertEqual(payloads[0]["world"]["counts"]["threat"], 1)
        self.assertTrue(any(e["type"] == "spawn_threat"
                            for e in payloads[0]["events"]))

    def test_far_threat_pulled_into_visible_range(self):
        s = self.session_cleared()
        far = self.ahead(s, 12.0)
        far[1] = s.world.pos[1] + 2.2
        s.mutations.put_nowait({"type": "spawn_threat", "pos": far})
        p = s.tick(DT)
        self.assertGreater(p["sensory"]["looming"], 0.3)
        self.assertTrue(any("pulled to 2.2 m" in e["text"]
                            for e in p["events"]))

    def test_clear_objects_counts_and_events_bounded(self):
        s = Session(self.conn, None)
        p = s.tick(DT)
        self.assertGreater(p["world"]["counts"]["total"], 0)
        s.mutations.put_nowait({"type": "place_food", "pos": [1, 0, 2]})
        s.mutations.put_nowait({"type": "spawn_threat"})
        s.tick(DT)
        s.mutations.put_nowait({"type": "clear_objects"})
        p = s.tick(DT)
        self.assertEqual(p["world"]["counts"]["total"], 0)
        self.assertEqual(p["world"]["foods"], [])
        self.assertEqual(p["world"]["obstacles"], [])
        self.assertIsNone(p["world"]["threat"])
        clear_events = [e for e in p["events"]
                        if e["type"] == "clear_objects"]
        self.assertEqual(len(clear_events), 1)
        self.assertIn("tick", clear_events[0])
        # Events log is bounded no matter how many mutations arrive.
        for i in range(80):
            s.apply({"type": "set_light", "on": bool(i % 2)})
        self.assertLessEqual(len(s.events), 50)

    def test_payload_breakdown_and_mode_event(self):
        s = Session(self.conn, None)
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_spiking"})
        p = s.tick(DT)
        json.dumps(p)
        self.assertEqual(p["mode"], "connectome_spiking")
        self.assertIn("motor_population", p)
        self.assertIn("motor_population_by_side", p)
        self.assertIn("motor_raw", p)  # max audit readout kept
        self.assertIn("commands_raw", p)
        comp = p["command_components"]
        self.assertEqual(comp["kind"], INTERFACE_KIND)
        for action in ("turn", "escape"):
            self.assertIn("connectome", comp[action])
            self.assertIn("interface_total", comp[action])
        self.assertIn("not_biology", p["decoder_calibration"]["kind"])
        self.assertTrue(any(e["type"] == "set_mode"
                            and "connectome_spiking" in e["text"]
                            for e in p["events"]))


if __name__ == "__main__":
    unittest.main()
