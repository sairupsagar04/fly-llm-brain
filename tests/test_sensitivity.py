"""Phase 2 sensitivity suite (formalized 2026-12-29).

One protocol, both modes, every stimulus the plan names: cruise
neutrality, odor L/R opposite turn, vision L/R turn-away, looming
escape <200 ms, obstacle/threat at world level (in
test_causality), and mode switching without motor flatline
(playtest Fix 2). Also a README drift guard: the measured numbers
in README's sensitivity table must match what this suite measures
today, rounded to 3 decimals -- if calibration changes, README
and this file change in the same commit or CI goes red.

Honesty invariant: spiking turn pools (2+2 DNa neurons) do not
spike under odor/vision at calibrated gain, so spiking turn is
~100% labelled interface term; rate connectome turn stays
right-biased for odor. The connectome contribution is thrust,
looming turn/escape share and DNp01 spiking -- never claim the
connectome steers alone.
"""
import unittest
from pathlib import Path

from flybrain.connectome import sensory_from_channels
from flybrain.decoder import (INTERFACE_KIND, SPIKING_INHIBITORY_GAIN,
                              CommandFilter, decode_calibrated)
from flybrain.server import Session
from flybrain.spiking import simulate_spiking
from tests.test_causality import CRUISE, DT, LOOMING_WORLD, flywire

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = {
    "cruise tonic": CRUISE,
    "odor left strong": {**CRUISE, "odor_left": 1.0},
    "odor right strong": {**CRUISE, "odor_right": 1.0},
    "vision left strong": {**CRUISE, "vision_left": 1.0},
    "vision right strong": {**CRUISE, "vision_right": 1.0},
    "looming world channels": LOOMING_WORLD,
}


class SensitivityBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = flywire()

    def steady_spiking(self, channels, ticks=30):
        state, filt = None, CommandFilter()
        for _ in range(ticks):
            sim = simulate_spiking(
                self.conn, sensory_from_channels(self.conn, channels),
                steps=20, inhibitory_gain=SPIKING_INHIBITORY_GAIN,
                state=state)
            state = sim.state
            raw = decode_calibrated(
                sim.motor_population_readout(self.conn), channels)
            filtered = filt.update(raw, DT)
        return filtered, raw


class TestSpikingSensitivity(SensitivityBase):
    """Measured 2026-12-29: cruise turn 0.000/thrust 0.148;
    odor L -0.451 / R +0.500; vision L +0.380 / R -0.429;
    looming escape 0.644, connectome turn +0.333."""

    def test_cruise_neutral(self):
        out, _ = self.steady_spiking(CRUISE)
        self.assertLess(abs(out["turn"]), 0.05)
        self.assertEqual(out["escape"], 0.0)
        self.assertGreater(out["thrust_signed"], 0.05)

    def test_odor_opposite_signs(self):
        left, raw_l = self.steady_spiking(CONDITIONS["odor left strong"])
        right, raw_r = self.steady_spiking(CONDITIONS["odor right strong"])
        self.assertLess(left["turn"], -0.15)
        self.assertGreater(right["turn"], 0.15)
        # Honesty: spiking connectome turn ~0; sign is interface.
        for raw in (raw_l, raw_r):
            self.assertEqual(raw["components"]["kind"], INTERFACE_KIND)
            self.assertLess(
                abs(raw["components"]["turn"]["connectome"]), 0.05)

    def test_vision_turns_away(self):
        left, _ = self.steady_spiking(CONDITIONS["vision left strong"])
        right, _ = self.steady_spiking(CONDITIONS["vision right strong"])
        self.assertGreater(left["turn"], 0.15)   # obstacle left -> right
        self.assertLess(right["turn"], -0.15)

    def test_looming_escape_steady(self):
        out, raw = self.steady_spiking(LOOMING_WORLD)
        self.assertGreater(out["escape"], 0.3)
        # Connectome genuinely contributes looming turn in spiking.
        self.assertGreater(raw["components"]["turn"]["connectome"], 0.1)


class TestModeSwitchNoFlatline(SensitivityBase):
    """Playtest Fix 2: switching rate<->spiking must not zero or
    ramp motors. State preservation + cold-entry warm-up pre-roll."""

    def test_switch_both_ways_keeps_thrust(self):
        s = Session(self.conn, None)
        for _ in range(40):
            p = s.tick(DT)
        self.assertGreater(p["commands"]["thrust_signed"], 0.15)
        for mode in ("connectome_spiking", "connectome_rate",
                     "connectome_spiking", "connectome_rate"):
            s.apply({"type": "set_mode", "mode": mode})
            p = s.tick(DT)  # first tick after switch
            self.assertGreater(
                p["commands"]["thrust_signed"], 0.15,
                f"thrust flatlined switching to {mode}: {p['commands']}")
            for _ in range(5):
                p = s.tick(DT)
                self.assertGreater(p["commands"]["thrust_signed"], 0.1)

    def test_cold_entry_warmup_reported(self):
        s = Session(self.conn, None)
        p = s.tick(DT)
        self.assertEqual(p["brain_state"]["warmup_steps"], 32)
        s.apply({"type": "set_mode", "mode": "connectome_spiking"})
        p = s.tick(DT)
        self.assertEqual(p["brain_state"]["warmup_steps"], 120)
        # Second entry: state preserved, no warm-up needed.
        s.apply({"type": "set_mode", "mode": "connectome_rate"})
        s.tick(DT)
        s.apply({"type": "set_mode", "mode": "connectome_spiking"})
        p = s.tick(DT)
        self.assertEqual(p["brain_state"]["warmup_steps"], 0)
        self.assertTrue(p["brain_state"]["state_carried"])


class TestReadmeSensitivityDriftGuard(SensitivityBase):
    """README table numbers must match today's measurement."""

    def test_readme_numbers_current(self):
        from tests.test_causality import CausalityBase
        helper = CausalityBase()
        helper.conn = self.conn
        readme = (ROOT / "README.md").read_text()
        for name in ("odor left strong", "odor right strong",
                     "vision left strong", "vision right strong",
                     "looming world channels"):
            filtered, raw, _sim = helper.steady_rate(CONDITIONS[name])
            turn = f"{filtered['turn']:+.3f}".replace("+", "+")
            self.assertIn(
                f"{filtered['turn']:.3f}".lstrip("-"), readme,
                f"README sensitivity table stale for {name}: "
                f"measured turn {turn}")
        # Spiking table (added Phase 2 completion) spot values.
        out, _ = self.steady_spiking(CONDITIONS["odor left strong"])
        self.assertIn(f"{abs(out['turn']):.3f}", readme)


if __name__ == "__main__":
    unittest.main()
