"""Phase 0+1 backend tests: instrumentation, persistent state, filtering.

Sensitivity numbers below were MEASURED on the shipped FlyWire extract
2026-12-28 (post-normalised, gain 1.6) with the exact protocol in
``TestSensitivity`` and are recorded in README.md. They deliberately do
NOT assert opposite-sign steering: odor-left vs odor-right turn is
side-blind (both positive) in both stateless and persistent modes.
That is Phase 2 decoder calibration; these tests pin the honest
baseline so Phase 2 has to move real numbers, not vibes.
"""
import json
import math
import random
import statistics
import unittest
from pathlib import Path

from flybrain.connectome import (load_connectome, sensory_from_channels,
                                 simulate)
from flybrain.decoder import (FILTER_DEADBAND, FILTER_TAU_S, CommandFilter,
                              decode_motor, filter_info)
from flybrain.server import Session, TickStats, health_payload
from flybrain.spiking import simulate_spiking
from flybrain.world import Obstacle, World, step_body

ROOT = Path(__file__).resolve().parent.parent
DT = 1 / 18


def sample():
    return load_connectome(ROOT / "data/connections.csv",
                           ROOT / "data/neurons.json",
                           source_label="SYNTHETIC")


def flywire():
    return load_connectome(ROOT / "data-flywire/connections.csv",
                           ROOT / "data-flywire/neurons.json",
                           source_label="FlyWire FAFB v783 subcircuit "
                                        "(CC BY-NC 4.0)")


def run_rate(conn, inj, steps, initial=None):
    """scipy path when available, stdlib otherwise (same update rule)."""
    try:
        from flybrain.fast import simulate_fast
        return simulate_fast(conn, inj, steps=steps, initial=initial)
    except RuntimeError:
        return simulate(conn, inj, steps=steps, initial=initial)


class TestPersistentRateState(unittest.TestCase):
    def test_split_calls_equal_one_long_call(self):
        c = sample()
        inj = sensory_from_channels(c, {"looming": 0.9, "odor_left": 0.4})
        whole = simulate(c, inj, steps=8)
        first = simulate(c, inj, steps=4)
        second = simulate(c, inj, steps=4, initial=first.final)
        for a, b in zip(whole.final, second.final):
            self.assertAlmostEqual(a, b, places=12)
        self.assertTrue(second.params["persistent_initial"])
        self.assertFalse(first.params["persistent_initial"])

    def test_initial_not_mutated_and_validated(self):
        c = sample()
        initial = [0.1] * c.n
        simulate(c, {}, steps=2, initial=initial)
        self.assertEqual(initial, [0.1] * c.n)
        with self.assertRaises(ValueError):
            simulate(c, {}, steps=2, initial=[0.0] * (c.n - 1))
        with self.assertRaises(ValueError):
            simulate(c, {}, steps=2, initial=[float("nan")] * c.n)

    def test_carried_state_decays_instead_of_snapping_to_zero(self):
        c = sample()
        inj = sensory_from_channels(c, {"looming": 0.95})
        excited = simulate(c, inj, steps=12)
        carried = simulate(c, {}, steps=4, initial=excited.final)
        stateless = simulate(c, {}, steps=4)
        self.assertEqual(max(abs(v) for v in stateless.final), 0.0)
        self.assertGreater(max(abs(v) for v in carried.final), 0.01)

    def test_session_carries_resets_on_reset_preserves_on_mode_change(self):
        s = Session(sample(), None)
        p1 = s.tick(DT)
        self.assertFalse(p1["brain_state"]["state_carried"])
        self.assertEqual(p1["brain_state"]["steps_per_tick"], 4)
        p2 = s.tick(DT)
        self.assertTrue(p2["brain_state"]["state_carried"])
        s.mutations.put_nowait({"type": "reset"})
        p3 = s.tick(DT)
        self.assertFalse(p3["brain_state"]["state_carried"])
        self.assertTrue(s.tick(DT)["brain_state"]["state_carried"])
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_spiking"})
        p4 = s.tick(DT)
        # Phase 2: first spiking entry is cold (no carried spike
        # state) but warm-up pre-roll runs so motors do not flatline.
        self.assertFalse(p4["brain_state"]["state_carried"])
        self.assertEqual(p4["brain_state"]["warmup_steps"], 120)
        self.assertEqual(p4["brain_state"]["steps_per_tick"], 20)
        self.assertTrue(s.tick(DT)["brain_state"]["state_carried"])
        # Switching back: rate state was PRESERVED, not reset
        # (playtest Fix 2 -- mode switch must not flatline motors).
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_rate"})
        p5 = s.tick(DT)
        self.assertTrue(p5["brain_state"]["state_carried"])
        self.assertEqual(p5["brain_state"]["warmup_steps"], 0)
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_spiking"})
        self.assertTrue(s.tick(DT)["brain_state"]["state_carried"])
        # Re-selecting the same mode is not a mode change: no reset.
        s.mutations.put_nowait({"type": "set_mode",
                                "mode": "connectome_spiking"})
        self.assertTrue(s.tick(DT)["brain_state"]["state_carried"])


class TestPersistentSpikingState(unittest.TestCase):
    def test_split_calls_equal_one_long_call(self):
        c = sample()
        inj = sensory_from_channels(c, {"looming": 0.9})
        whole = simulate_spiking(c, inj, steps=20)
        first = simulate_spiking(c, inj, steps=10)
        second = simulate_spiking(c, inj, steps=10, state=first.state)
        self.assertEqual(
            [a + b for a, b in zip(first.spike_counts, second.spike_counts)],
            whole.spike_counts)
        for a, b in zip(whole.state.membrane, second.state.membrane):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(whole.state.prev_spikes,
                         second.state.prev_spikes)
        self.assertTrue(second.params["persistent_state"])

    def test_state_not_mutated_and_validated(self):
        c = sample()
        first = simulate_spiking(c, {}, steps=5)
        membrane_before = list(first.state.membrane)
        simulate_spiking(c, {}, steps=5, state=first.state)
        self.assertEqual(first.state.membrane, membrane_before)
        bad = simulate_spiking(c, {}, steps=1).state
        bad.membrane = bad.membrane[:-1]
        with self.assertRaises(ValueError):
            simulate_spiking(c, {}, steps=1, state=bad)


class TestCommandFilter(unittest.TestCase):
    def zero_seeded(self):
        f = CommandFilter()
        f.reset({k: 0.0 for k in FILTER_TAU_S})
        return f

    def test_step_response_matches_ema_and_is_monotonic(self):
        f = self.zero_seeded()
        alpha = 1 - math.exp(-DT / FILTER_TAU_S["turn"])
        outs = [f.update({"turn": 1.0}, DT)["turn"] for _ in range(12)]
        self.assertAlmostEqual(outs[0], alpha, places=12)
        self.assertTrue(all(b > a for a, b in zip(outs, outs[1:])))
        self.assertGreater(outs[5], 0.9)   # ~0.91 after 6 ticks
        self.assertLess(outs[-1], 1.0)      # approaches, never overshoots

    def test_escape_responds_faster_than_turn(self):
        f = self.zero_seeded()
        out = f.update({"turn": 1.0, "escape": 1.0}, DT)
        self.assertGreater(out["escape"], out["turn"])

    def test_deadband_after_smoothing_accumulates_weak_cues(self):
        # A consistent cue just below the deadband must accumulate in
        # the EMA state even though the emitted command stays 0. If
        # deadband were applied BEFORE smoothing, the state would stay
        # at 0 and the final stronger tick could not cross the
        # deadband in one step (alpha*0.01 = 0.0033 < 0.004).
        f = self.zero_seeded()
        for _ in range(30):
            out = f.update({"turn": 0.0039}, DT)
        self.assertEqual(out["turn"], 0.0)  # below deadband: suppressed
        out = f.update({"turn": 0.01}, DT)
        self.assertGreater(out["turn"], FILTER_DEADBAND["turn"])

    def test_deadband_suppresses_smoothed_micro_jitter(self):
        f = self.zero_seeded()
        for v in (0.002, -0.002, 0.001, -0.003, 0.002):
            self.assertEqual(f.update({"turn": v}, DT)["turn"], 0.0)

    def test_first_update_seeds_without_ramp_and_reset_reseeds(self):
        f = CommandFilter()
        out = f.update({"turn": 0.5, "thrust_signed": 0.8}, DT)
        self.assertAlmostEqual(out["turn"], 0.5)
        self.assertAlmostEqual(out["thrust"], 0.8)
        f.reset()
        out = f.update({"turn": -0.25}, DT)
        self.assertAlmostEqual(out["turn"], -0.25)

    def test_derived_keys_consistent_with_filtered_core(self):
        f = self.zero_seeded()
        out = f.update({"turn": -0.6, "thrust_signed": -0.4,
                        "escape": 0.5, "climb": 0.3}, DT)
        self.assertAlmostEqual(out["left_turn"], -out["turn"])
        self.assertEqual(out["right_turn"], 0.0)
        self.assertEqual(out["thrust"], 0.0)
        self.assertAlmostEqual(out["dive"], -out["thrust_signed"])
        self.assertAlmostEqual(out["pitch"],
                               -out["thrust_signed"] * 0.35)

    def test_white_noise_variance_reduced(self):
        rng = random.Random(7)
        f = self.zero_seeded()
        raw, out = [], []
        for _ in range(5000):
            v = rng.gauss(0, 0.05)
            raw.append(v)
            out.append(f.update({"turn": v}, DT)["turn"])
        ratio = statistics.pvariance(out) / statistics.pvariance(raw)
        self.assertLess(ratio, 0.35)  # measured ~0.20

    def test_constants_exposed_and_below_measured_cruise_bias(self):
        info = filter_info()
        self.assertEqual(info["tau_s"], FILTER_TAU_S)
        self.assertEqual(info["deadband"], FILTER_DEADBAND)
        self.assertIn("not_biology", info["kind"])
        # Validate against raw motor scale: turn deadband must stay
        # well under the measured FlyWire cruise turn bias (+0.0224),
        # or real (if weak) steering would be deadbanded away. Phase 2
        # gain changes must re-run this check.
        self.assertLess(FILTER_DEADBAND["turn"], 0.0224 / 2)


class TestPayloadSeqAndTimestamps(unittest.TestCase):
    def test_seq_timestamps_tick_ms_and_raw_commands(self):
        s = Session(sample(), None)
        payloads = [s.tick(DT) for _ in range(5)]
        self.assertEqual([p["seq"] for p in payloads], [1, 2, 3, 4, 5])
        mono = [p["server_time"]["monotonic_s"] for p in payloads]
        wall = [p["server_time"]["wall_unix"] for p in payloads]
        self.assertTrue(all(b >= a for a, b in zip(mono, mono[1:])))
        self.assertTrue(all(b >= a for a, b in zip(wall, wall[1:])))
        for p in payloads:
            self.assertGreater(p["tick_ms"], 0)
            self.assertIn("commands_raw", p)
            self.assertEqual(p["decoder_filter"]["deadband"],
                             FILTER_DEADBAND)
            json.dumps(p)

    def test_seq_never_resets_on_world_reset(self):
        s = Session(sample(), None)
        s.tick(DT)
        s.tick(DT)
        s.mutations.put_nowait({"type": "reset"})
        p = s.tick(DT)
        self.assertEqual(p["seq"], 3)
        self.assertEqual(p["tick"], 1)  # world tick restarts, seq does not


class TestHealthPayload(unittest.TestCase):
    def test_tick_stats_snapshot_math(self):
        stats = TickStats(window=4)
        snap = stats.snapshot()
        self.assertIsNone(snap["last"])
        self.assertEqual(snap["samples"], 0)
        for ms in (10.0, 20.0, 60.0, 30.0, 40.0):
            stats.record(ms)
        snap = stats.snapshot()  # window keeps last 4: 20,60,30,40
        self.assertEqual(snap["last"], 40.0)
        self.assertEqual(snap["avg"], 37.5)
        self.assertEqual(snap["max"], 60.0)
        self.assertEqual(snap["total_ticks"], 5)
        self.assertEqual(snap["over_budget_in_window"], 1)

    def test_health_fields_and_flywire_load_warnings(self):
        conn = flywire()
        stats = TickStats()
        s = Session(conn, None, tick_stats=stats)
        for _ in range(3):
            s.tick(DT)
        h = health_payload(conn, None, False, tick_stats=stats)
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["llm_status"], "connectome-only")
        self.assertIn("wall_unix", h["server_time"])
        self.assertIn("monotonic_s", h["server_time"])
        self.assertIn("wall_iso_utc", h["server_time"])
        for key in ("last", "avg", "max"):
            self.assertIsInstance(h["tick_ms"][key], float)
            self.assertGreater(h["tick_ms"][key], 0)
        self.assertEqual(h["tick_ms"]["total_ticks"], 3)
        self.assertLessEqual(h["tick_ms"]["avg"], h["tick_ms"]["max"])
        warnings = h["load_warnings"]
        self.assertEqual(warnings["unreachable_motor_neurons"], 9)
        self.assertEqual(warnings["missing_modalities"],
                         ["mechanosensory", "gustatory",
                          "thermosensory", "hygrosensory"])
        self.assertTrue(any("unreachable" in w
                            for w in warnings["warnings"]))
        self.assertEqual(h["connectome"]["unreachable_motor_neurons"], 9)
        self.assertEqual(h["decoder_filter"]["tau_s"], FILTER_TAU_S)
        self.assertEqual(
            h["persistent_state"]["rate"]["steps_per_tick"], 4)
        self.assertEqual(
            h["persistent_state"]["spiking"]["steps_per_tick"], 20)
        json.dumps(h)


class TestCollisionSmoothing(unittest.TestCase):
    SENSORY = {"odor": 0.0, "vision_left": 0.0, "vision_center": 0.0,
               "vision_right": 0.0, "looming": 0.0}
    COMMANDS = {"turn": 0.0, "thrust": 0.0, "escape": 0.0, "climb": 0.0}

    def world_overlapping(self, dh, radius=0.55):
        obstacle = Obstacle(1, [0.0, 0.0, 0.0], radius, 2.0, "rock")
        w = World(obstacles=[obstacle], foods=[])
        w.pos = [dh, 1.0, 0.0]
        w.heading = math.pi / 2  # facing +x, away from obstacle centre
        w.speed_smooth = 0.45
        return w

    def test_shallow_push_spread_over_ticks_not_teleport(self):
        radius, dh = 0.55, 0.60
        push = radius + 0.18 - dh  # 0.13 m to the old teleport boundary
        w = self.world_overlapping(dh, radius)
        step_body(w, dict(self.COMMANDS), dict(self.SENSORY), DT)
        # One tick must NOT reach the old instant boundary (0.73).
        self.assertLess(w.pos[0], radius + 0.18)
        self.assertGreater(w.pos[0], dh)  # but it did move outward
        self.assertGreater(math.hypot(*w.impulse_vel), 0.0)
        # Correction completes over the following ticks: fly ends up
        # outside the contact radius with the queue drained.
        for _ in range(12):
            step_body(w, dict(self.COMMANDS), dict(self.SENSORY), DT)
        self.assertGreaterEqual(w.pos[0], radius + 0.16)
        self.assertEqual(w.pending_correction_ticks, 0)

    def test_deep_penetration_gets_large_fraction_immediately(self):
        radius, dh = 0.55, 0.10
        push = radius + 0.18 - dh
        w = self.world_overlapping(dh, radius)
        step_body(w, dict(self.COMMANDS), dict(self.SENSORY), DT)
        # >=60% of push applied at once (plus flight motion), so the
        # fly cannot sit near the centre waiting for installments.
        self.assertGreaterEqual(w.pos[0] - dh, 0.6 * push)

    def test_impulse_decays(self):
        w = self.world_overlapping(0.60)
        step_body(w, dict(self.COMMANDS), dict(self.SENSORY), DT)
        first = math.hypot(*w.impulse_vel)
        w.pos = [5.0, 1.0, 0.0]  # clear of the obstacle
        w.pending_correction = [0.0, 0.0]
        w.pending_correction_ticks = 0
        step_body(w, dict(self.COMMANDS), dict(self.SENSORY), DT)
        self.assertLess(math.hypot(*w.impulse_vel), first)


# Measured 2026-12-28 on data-flywire (post-normalised, gain 1.6).
# Protocol: channels held constant; stateless = 12 steps from a=0;
# persistent = 30 ticks x 4 steps/tick carried activation (the live
# bridge configuration). cruise_tonic vision_center=0.255 is the
# light-derived tonic drive channels_from_sensory produces in cruise
# (0.85 light x 0.3). Values: (turn, thrust, escape).
SENSITIVITY = {
    "silence": ({}, (0.0000, 0.0000, 0.0000), (0.0000, 0.0000, 0.0000)),
    "cruise_tonic": ({"vision_center": 0.255},
                     (0.0224, 0.2290, 0.0000), (0.0227, 0.2298, 0.0000)),
    "odor_left_strong": ({"vision_center": 0.255, "odor_left": 1.0},
                         (0.0312, 0.3615, 0.0000), (0.0249, 0.3716, 0.0000)),
    "odor_right_strong": ({"vision_center": 0.255, "odor_right": 1.0},
                          (0.0299, 0.7348, 0.0000), (0.0352, 0.7388, 0.0000)),
    "vision_left_strong": ({"vision_center": 0.255, "vision_left": 1.0},
                           (0.0135, 0.5511, 0.0000), (0.0122, 0.5523, 0.0000)),
    "vision_right_strong": ({"vision_center": 0.255, "vision_right": 1.0},
                            (0.0617, 0.5181, 0.0000), (0.0671, 0.5200, 0.0000)),
    "looming_full": ({"vision_center": 0.255, "looming": 1.0},
                     (-0.0425, 0.4410, 0.0265), (-0.0307, 0.4420, 0.0255)),
    "bilateral_odor": ({"vision_center": 0.255, "odor_left": 1.0,
                        "odor_right": 1.0},
                       (0.0390, 0.7760, 0.0000), (0.0378, 0.7738, 0.0000)),
}


class TestSensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = flywire()
        cls.measured = {}
        for name, (channels, _s, _p) in SENSITIVITY.items():
            inj = sensory_from_channels(cls.conn, channels)
            stateless = decode_motor(
                run_rate(cls.conn, inj, 12).motor_readout(cls.conn))
            activation = None
            for _ in range(30):
                sim = run_rate(cls.conn, inj, 4, activation)
                activation = sim.final
            persistent = decode_motor(sim.motor_readout(cls.conn))
            cls.measured[name] = (stateless, persistent)

    def test_recorded_numbers_reproduce(self):
        for name, (_ch, stateless_exp, persistent_exp) in \
                SENSITIVITY.items():
            stateless, persistent = self.measured[name]
            for got, exp in zip(
                    (stateless["turn"], stateless["thrust"],
                     stateless["escape"]), stateless_exp):
                self.assertAlmostEqual(got, exp, delta=0.0015,
                                       msg=f"{name} stateless")
            for got, exp in zip(
                    (persistent["turn"], persistent["thrust"],
                     persistent["escape"]), persistent_exp):
                self.assertAlmostEqual(got, exp, delta=0.0015,
                                       msg=f"{name} persistent")

    def test_honest_baseline_side_blind_turn_not_fixed_by_persistence(self):
        # Odor side does NOT flip turn sign in either mode -- both
        # positive (right-biased). Persistence slightly widens the
        # magnitude gap but settles into the same symmetrical
        # attractor; lateralisation is Phase 2, not claimed here.
        for idx in (0, 1):
            left = self.measured["odor_left_strong"][idx]["turn"]
            right = self.measured["odor_right_strong"][idx]["turn"]
            self.assertGreater(left, 0)
            self.assertGreater(right, 0)
            self.assertLess(abs(left - right), 0.02)
        # Vision side likewise never produces a left turn.
        for idx in (0, 1):
            self.assertGreater(
                self.measured["vision_left_strong"][idx]["turn"], 0)
            self.assertGreater(
                self.measured["vision_right_strong"][idx]["turn"], 0)
        # Looming escape stays small; odor thrust is strongly
        # asymmetric (extraction imbalance), recorded not hidden.
        self.assertLess(self.measured["looming_full"][1]["escape"], 0.05)
        self.assertGreater(
            self.measured["odor_right_strong"][1]["thrust"]
            - self.measured["odor_left_strong"][1]["thrust"], 0.3)
        # Deadband validated against the raw cruise turn readout.
        self.assertLess(FILTER_DEADBAND["turn"],
                        self.measured["cruise_tonic"][1]["turn"] / 2)


if __name__ == "__main__":
    unittest.main()
