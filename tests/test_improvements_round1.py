"""2026-12-31 improvements pass: connectome share, taste, learning.

Measured before/after (rate, steady, MaleCNS):
- vision turn connectome share 0.3%/7.3% -> 32%/28% (evoked
  composite readout; interface coefficients unchanged --
  reducing them broke forage/choice missions, measured)
- looming escape connectome share 42% -> 50% (gain 1.1 -> 1.5)
- odor turn share stays ~5%: the graph does not lateralise odor
  correctly; sign remains the labelled interface term (asserted).
- gustatory pool: 211 MaleCNS neurons, mean cruise ~0.24,
  taste=1 ~0.97; no sweet/bitter valence in annotations.
- learning: Rescorla-Wagner, labelled modelled plasticity.
"""
import unittest
from pathlib import Path

from flybrain.causality import causality_payload, pool_means
from flybrain.connectome import load_connectome, sensory_from_channels
from flybrain.decoder import RATE_INHIBITORY_GAIN, decode_calibrated
from flybrain.fast import simulate_fast
from flybrain.learning import AssociativeMemory
from flybrain.server import Session

ROOT = Path(__file__).resolve().parent.parent
CRUISE = {"vision_center": 0.255}


def malecns():
    return load_connectome(
        ROOT / "data-malecns/connections.csv.gz.b64",
        ROOT / "data-malecns/neurons.json",
        source_label="MaleCNS v1.0 male CNS subcircuit (CC BY 4.0)")


class ImprovementsBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def steady(self, channels, ticks=40):
        act = None
        for _ in range(ticks):
            sim = simulate_fast(
                self.conn, sensory_from_channels(self.conn, channels),
                steps=4, initial=act,
                inhibitory_gain=RATE_INHIBITORY_GAIN)
            act = list(sim.final)
        raw = decode_calibrated(
            sim.motor_population_readout(self.conn), channels,
            brain_source="malecns", mode="rate",
            population_by_side=sim.motor_population_by_side(self.conn))
        return raw, sim


class TestConnectomeShare(ImprovementsBase):
    def share(self, comp):
        d = abs(comp["connectome"]) + abs(comp["interface_total"])
        return abs(comp["connectome"]) / d if d else 0.0

    def test_vision_turn_share_up(self):
        for ch, sign in (({**CRUISE, "vision_left": 1.0}, 1),
                         ({**CRUISE, "vision_right": 1.0}, -1)):
            raw, _ = self.steady(ch)
            comp = raw["components"]["turn"]
            self.assertEqual(
                comp["readout"],
                "malecns_evoked_composite_dna_walk_escape_side")
            self.assertGreater(self.share(comp), 0.25)
            self.assertEqual(1 if raw["turn"] > 0 else -1, sign)
            self.assertGreater(abs(raw["turn"]), 0.3)

    def test_odor_sign_still_interface_disclosed(self):
        left, _ = self.steady({**CRUISE, "odor_left": 1.0})
        right, _ = self.steady({**CRUISE, "odor_right": 1.0})
        self.assertLess(left["turn"], -0.3)
        self.assertGreater(right["turn"], 0.3)
        # Honesty: connectome odor component is left-signed on both
        # sides; the interface term carries the sign flip.
        self.assertLess(
            right["components"]["turn"]["connectome"], 0.0)
        self.assertLess(
            self.share(right["components"]["turn"]), 0.15)

    def test_looming_escape_share_up_cruise_calm(self):
        cruise, _ = self.steady(CRUISE)
        self.assertLess(abs(cruise["turn"]), 0.05)
        self.assertEqual(cruise["escape"], 0.0)
        raw, _ = self.steady({**CRUISE, "vision_left": 0.8,
                              "vision_right": 0.8, "looming": 1.0,
                              "mechanosensory": 0.5})
        comp = raw["components"]["escape"]
        self.assertGreater(self.share(comp), 0.45)
        self.assertGreater(raw["escape"], 0.8)


class TestTastePool(ImprovementsBase):
    def test_gustatory_pool_driven_by_taste_intensity(self):
        _raw, sim_cruise = self.steady(CRUISE)
        _raw, sim_taste = self.steady({**CRUISE, "gustatory": 1.0})
        cruise = pool_means(self.conn, sim_cruise.final)["gustatory"]
        taste = pool_means(self.conn, sim_taste.final)["gustatory"]
        self.assertEqual(cruise["count"], 211)
        self.assertGreater(taste["mean"], cruise["mean"] + 0.4)
        self.assertGreater(taste["mean"], 0.8)

    def test_causality_taste_pool_labelled(self):
        raw, sim = self.steady({**CRUISE, "gustatory": 1.0,
                                "taste_sweet": 1.0})
        payload = causality_payload(
            tick=1, state="FORAGING", mode="connectome_rate",
            brain_source="malecns",
            sensory={"taste_sweet": 1.0}, channels={"gustatory": 1.0},
            conn=self.conn, final=sim.final,
            components=raw["components"],
            commands={"turn": raw["turn"], "escape": raw["escape"],
                      "thrust_signed": raw["thrust_signed"],
                      "climb": raw["climb"],
                      "proboscis_extend": raw["proboscis_extend"]},
            commands_raw=raw, gf_cut=False)
        self.assertEqual(payload["taste_pool"]["count"], 211)
        self.assertIsNotNone(payload["taste_pool"]["mean"])
        self.assertIn("valence", payload["taste_pool"]["route"])


class TestLearning(unittest.TestCase):
    def test_conditioning_and_extinction(self):
        mem = AssociativeMemory()
        out = mem.run_conditioning(trials=20, extinction=6)
        self.assertEqual(len(out["history"]), 46)
        # Paired cue learned, then partially extinguished; unpaired ~0.
        peak = max(r["weights"]["odor_a"] for r in out["history"])
        self.assertGreater(peak, 0.95)
        self.assertLess(out["weights"]["odor_a"], peak)
        self.assertGreater(out["weights"]["odor_a"], 0.1)
        self.assertEqual(out["weights"]["odor_b"], 0.0)
        self.assertIn("not_biology", out["kind"])
        self.assertLessEqual(out["learned_odor_bias"], 0.18)

    def test_learned_bias_moves_turn_labelled(self):
        base = decode_calibrated({}, {**CRUISE, "odor_right": 1.0})
        learned = decode_calibrated(
            {}, {**CRUISE, "odor_right": 1.0,
                 "learned_odor_bias": 0.18})
        self.assertGreater(learned["turn"], base["turn"] + 0.1)
        comp = learned["components"]["turn"]
        self.assertGreater(comp["interface_learned"], 0.1)
        self.assertIn("not_biology", comp["learned_kind"])

    def test_session_learning_payload_and_action(self):
        conn = malecns()
        s = Session(conn, None)
        s.apply({"type": "run_learning", "trials": 20,
                 "extinction": 6})
        p = s.tick(1 / 18)
        self.assertEqual(len(p["learning"]["history"]), 46)
        self.assertGreater(p["learning"]["weights"]["odor_a"], 0.1)
        s.apply({"type": "reset_learning"})
        p = s.tick(1 / 18)
        self.assertEqual(p["learning"]["history"], [])


if __name__ == "__main__":
    unittest.main()
