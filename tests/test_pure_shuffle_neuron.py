"""Pure-connectome toggle, shuffle bench, neuron inspect/silence.

Measured anchors (MaleCNS, 2026-12-31):
- Shuffle bench, 20 seeds, pure decode: looming escape real
  +0.370 vs shuffled +0.063±0.019 (z=+15.8, topology-carried);
  vision lateralisation +0.166 vs +0.029±0.094 (z=+1.47, not
  carried by the z>=2 criterion); odor lateralisation +0.002
  vs +0.025±0.191 (z=-0.12, not carried). Tests assert the
  invariants + verdict logic, not these exact values (they are
  recorded in the bench result / docs), except looming escape
  beating shuffles on a small seed count.
- Pure mode: every applied interface component is exactly 0.
"""
import unittest
from pathlib import Path

from flybrain.connectome import (load_connectome, simulate,
                                 sensory_from_channels)
from flybrain.decoder import (DISABLED_IN_PURE_MODE,
                              decode_calibrated, pure_connectome_info)
from flybrain.fast import simulate_fast
from flybrain.neuron_tools import (inspect_neuron,
                                   neuron_ids_by_name,
                                   search_neurons)
from flybrain.pipeline import run_scenario
from flybrain.server import (Session, health_payload,
                             shuffle_bench_state,
                             trigger_shuffle_bench)
from flybrain.shuffle_bench import (degree_preserving_shuffle,
                                    run_shuffle_bench,
                                    shuffle_invariants)
from flybrain.spiking import simulate_spiking

ROOT = Path(__file__).resolve().parent.parent
ALL_INTERFACE_CHANNELS = {
    "odor_left": 0.2, "odor_right": 1.0, "vision_left": 1.0,
    "vision_center": 1.0, "vision_right": 0.1, "looming": 1.0,
    "taste_bitter": 1.0, "bitter_side": 1.0, "taste_sweet": 1.0,
    "feeding": 1.0, "learned_odor_bias": 0.18,
}
POP = {"turn_right": 0.01, "turn_left": 0.02, "flight": 0.03,
       "stop": 0.01, "escape_jump": 0.2, "walk": 0.01,
       "proboscis_extend": 0.02}


def synthetic():
    return load_connectome(
        ROOT / "data/connections.csv", ROOT / "data/neurons.json",
        source_label="SYNTHETIC SAMPLE (not FlyWire)")


def malecns():
    conn = load_connectome(
        ROOT / "data-malecns/connections.csv.gz.b64",
        ROOT / "data-malecns/neurons.json",
        source_label="MaleCNS v1.0 male CNS subcircuit (CC BY 4.0)")
    conn.load_report["brain_source"] = "malecns"
    return conn


class TestPureDecoder(unittest.TestCase):
    def test_pure_zeroes_every_interface_term(self):
        d = decode_calibrated(POP, ALL_INTERFACE_CHANNELS,
                              brain_source="malecns",
                              pure_connectome=True)
        self.assertTrue(d["pure_connectome"])
        self.assertEqual(
            d["steering_mode"],
            "pure_connectome_no_interface_steering")
        comp = d["components"]
        self.assertEqual(comp["disabled_interface_terms"],
                         list(DISABLED_IN_PURE_MODE))
        for key in ("turn", "escape", "thrust", "proboscis_extend"):
            self.assertEqual(comp[key]["interface_total"], 0.0, key)
            self.assertEqual(
                comp[key]["connectome_share"], 1.0, key)
            self.assertEqual(d["shares"][key]["interface_share"],
                             0.0, key)
        # Would-be audit shows what was removed, unapplied.
        would = comp["interface_disabled_would_be"]
        self.assertGreater(would["interface_odor"], 0.4)
        self.assertEqual(would["interface_looming"], 0.55)
        self.assertLess(would["interface_proboscis_bitter"], 0)
        # Commands are exactly the connectome components (clamped).
        self.assertAlmostEqual(
            d["turn"], comp["turn"]["connectome"], places=9)

    def test_calibrated_default_unchanged_labelled(self):
        d = decode_calibrated(POP, ALL_INTERFACE_CHANNELS,
                              brain_source="malecns")
        self.assertFalse(d["pure_connectome"])
        self.assertEqual(
            d["steering_mode"],
            "calibrated_with_labelled_interface_steering")
        self.assertIsNone(
            d["components"]["interface_disabled_would_be"])
        self.assertGreater(
            d["components"]["turn"]["interface_total"], 0)
        self.assertLess(d["shares"]["turn"]["connectome_share"], 1)

    def test_pure_info_labels_expected_odor_failure(self):
        info = pure_connectome_info()
        self.assertIn("odor", info["expected_failure"].lower())
        self.assertEqual(set(info["disabled_interface_terms"]),
                         set(DISABLED_IN_PURE_MODE))

    def test_pipeline_pure_flag(self):
        conn = synthetic()
        pure = run_scenario(conn, "looming shadow", use_llm=False,
                            pure_connectome=True)
        calib = run_scenario(conn, "looming shadow", use_llm=False)
        self.assertTrue(pure.pure_connectome)
        self.assertEqual(
            pure.command_components["escape"]["interface_total"],
            0.0)
        self.assertGreater(
            calib.command_components["escape"]["interface_total"],
            0.3)
        self.assertEqual(pure.command_shares["escape"]
                         ["connectome_share"], 1.0)
        self.assertEqual(pure.to_dict()["steering_mode"],
                         pure.steering_mode)


class TestShuffle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = synthetic()

    def test_invariants_exact_and_seeded(self):
        a = degree_preserving_shuffle(self.conn, seed=7)
        b = degree_preserving_shuffle(self.conn, seed=7)
        c = degree_preserving_shuffle(self.conn, seed=8)
        self.assertEqual(a.indices, b.indices)  # seeded
        self.assertNotEqual(a.indices, c.indices)
        inv = shuffle_invariants(self.conn, a)
        self.assertTrue(all(inv[k] for k in (
            "neurons_equal", "edges_equal", "in_degree_preserved",
            "out_degree_preserved", "weight_multiset_preserved")))
        self.assertEqual(inv["duplicate_pairs"], 0)
        self.assertEqual(inv["self_loops"], 0)
        self.assertIn("shuffle", a.source_label)

    def test_bench_structure_and_verdict(self):
        result = run_shuffle_bench(self.conn, brain_source="custom",
                                   seeds=3)
        self.assertEqual(result["seeds"], [0, 1, 2])
        for name in ("odor_lateralisation",
                     "vision_lateralisation",
                     "looming_escape_above_cruise"):
            m = result["metrics"][name]
            self.assertEqual(m["n_seeds"], 3)
            self.assertIn("effect_z", m)
            self.assertIn(name, result["verdict"]["per_metric"])
        self.assertIn("pure_connectome=True",
                      result["protocol"]["decoder"])
        self.assertTrue(
            result["invariants_first_seed"]["in_degree_preserved"])

    def test_malecns_looming_escape_beats_shuffle(self):
        conn = malecns()
        shuffled = degree_preserving_shuffle(conn, seed=0)
        inv = shuffle_invariants(conn, shuffled)
        self.assertTrue(inv["in_degree_preserved"])
        self.assertTrue(inv["out_degree_preserved"])
        self.assertTrue(inv["weight_multiset_preserved"])
        self.assertEqual(
            (inv["duplicate_pairs"], inv["self_loops"]), (0, 0))
        result = run_shuffle_bench(conn, brain_source="malecns",
                                   seeds=3)
        esc = result["metrics"]["looming_escape_above_cruise"]
        self.assertGreater(esc["real"], esc["shuffled_max"])
        self.assertTrue(result["verdict"]["per_metric"]
                        ["looming_escape_above_cruise"]
                        ["topology_carried"])


class TestNeuronTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = malecns()

    def test_inspect_dnp01(self):
        ids = neuron_ids_by_name(self.conn, "DNp01")
        self.assertEqual(len(ids), 2)
        activity = [0.0] * self.conn.n
        activity[self.conn.index[ids[0]]] = 0.42
        info = inspect_neuron(self.conn, ids[0],
                              activity=activity)
        self.assertEqual(info["type"], "DNp01")
        self.assertEqual(info["action"], "escape_jump")
        self.assertIn(info["side"], ("left", "right"))
        self.assertEqual(info["activity"], 0.42)
        self.assertGreater(info["in_degree"], 0)
        self.assertTrue(info["inputs"])
        self.assertIn("pre_id", info["inputs"][0])
        self.assertIn("weight", info["inputs"][0])
        with self.assertRaises(KeyError):
            inspect_neuron(self.conn, "no-such-neuron")

    def test_search_exact_type_first(self):
        found = search_neurons(self.conn, "DNp01")
        self.assertEqual(found["total"], 2)
        self.assertEqual({m["name"] for m in found["matches"]},
                         {"DNp01"})
        self.assertEqual(search_neurons(self.conn, "")["total"], 0)

    def test_silence_all_engines(self):
        conn = synthetic()
        sens = {n.id: 1.0 for n in conn.by_role("sensory")}
        target = conn.by_role("motor")[0].id
        for fn in (simulate, simulate_fast):
            sim = fn(conn, sens, steps=12, silenced_ids=[target])
            self.assertEqual(sim.final[conn.index[target]], 0.0)
            self.assertEqual(sim.params["silenced_ids"], [target])
        spike = simulate_spiking(conn, sens, steps=60,
                                 silenced_ids=[target])
        self.assertEqual(spike.final[conn.index[target]], 0.0)
        self.assertEqual(spike.spike_counts[conn.index[target]], 0)
        with self.assertRaises(KeyError):
            simulate(conn, sens, silenced_ids=["nope"])


class TestServerWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = synthetic()

    def test_session_pure_and_silence_and_inspect(self):
        s = Session(self.conn, None)
        payload = s.tick(1 / 18)
        self.assertFalse(payload["pure_connectome"])
        self.assertIn("command_shares", payload)
        self.assertEqual(payload["silenced_ids"], [])
        target = self.conn.by_role("motor")[0].id
        s.apply({"type": "set_pure_connectome", "on": True})
        s.apply({"type": "silence_neuron", "id": target})
        s.apply({"type": "inspect_neuron", "id": target})
        s.apply({"type": "search_neurons", "query": target})
        payload = s.tick(1 / 18)
        self.assertTrue(payload["pure_connectome"])
        self.assertEqual(
            payload["steering_mode"],
            "pure_connectome_no_interface_steering")
        self.assertEqual(
            payload["command_components"]["turn"]
            ["interface_total"], 0.0)
        self.assertEqual(payload["silenced_ids"], [target])
        self.assertEqual(payload["neuron_inspect"]["id"], target)
        self.assertTrue(payload["neuron_inspect"]["silenced"])
        self.assertEqual(payload["neuron_inspect"]["activity"],
                         0.0)
        self.assertGreaterEqual(payload["neuron_search"]["total"],
                                1)
        self.assertEqual(payload["causality"]["pure_connectome"],
                         True)
        # Atomic reject of a bad silence list.
        s.apply({"type": "set_silenced",
                 "ids": [target, "no-such"]})
        self.assertEqual(s.silenced_ids, {target})
        s.apply({"type": "clear_silenced"})
        s.apply({"type": "set_pure_connectome", "on": False})
        payload = s.tick(1 / 18)
        self.assertEqual(payload["silenced_ids"], [])
        self.assertFalse(payload["pure_connectome"])

    def test_health_blocks_and_shuffle_cache(self):
        health = health_payload(self.conn, None, False)
        self.assertEqual(health["pure_connectome"]["kind"],
                         "pure_connectome_no_interface_steering")
        self.assertIn("inspect", health["neuron_tools"])
        self.assertIn(health["shuffle_bench"]["status"],
                      ("not_run", "running", "done", "error"))
        state = trigger_shuffle_bench(self.conn, "custom",
                                      seeds=2, sync=True)
        self.assertEqual(state["status"], "done")
        self.assertIn("verdict", state)
        self.assertEqual(shuffle_bench_state("custom", 2)["status"],
                         "done")


if __name__ == "__main__":
    unittest.main()
