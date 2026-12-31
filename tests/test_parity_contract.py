"""Browser/Python parity contract (docs/CI track, 2026-12-31).

The Python backend (flybrain/) and the browser fallback
(frontend/src/sim/) are two implementations of the same meadow.
flybrain/world.py claims to mirror the frontend sensing formulas;
this test makes that claim checkable instead of aspirational.

Method: read both source trees as text. Python constants are pulled
with `ast` + `ast.literal_eval` (no imports of flybrain, so this
test cannot be fooled by import-time state); TypeScript constants
are pulled with anchored regexes. If a constant is renamed or moved,
extraction fails loudly -- update the extractor, do not delete the
assertion.

Two kinds of assertion live here:

1. MATCH: constants that must stay identical on both sides.
2. KNOWN MISMATCH: places where the two sides deliberately (or
   accidentally) diverge today. Each is pinned to its current pair
   of values and explained, so fixing the divergence fails this
   test and forces the docs/honesty text to be updated with it.
   A pinned mismatch is documentation, not approval.

Server-only constants (decoder gains, bilateral coefficients,
command-filter tau/deadband, response thresholds) have no browser
counterpart by design: the fallback is a reflex/MLP hybrid, not a
second connectome decoder. test_server_only_constants_stay_server_only
pins that boundary so nobody quietly forks the calibration into
TypeScript where it would drift.
"""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def py_constants(rel: str) -> dict:
    """Top-level literal assignments NAME = <literal> in a .py file."""
    tree = ast.parse(read(rel))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass  # computed value; not a literal constant
    return out


def ts_number(src: str, pattern: str, what: str) -> float:
    m = re.search(pattern, src)
    if not m:
        raise AssertionError(f"could not extract {what} from TypeScript")
    return float(m.group(1))


def ts_number_list(src: str, pattern: str, what: str) -> list:
    m = re.search(pattern, src)
    if not m:
        raise AssertionError(f"could not extract {what} from TypeScript")
    return [float(x) for x in m.group(1).split(",") if x.strip()]


class ParityContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world_py = py_constants("flybrain/world.py")
        cls.decoder_py = py_constants("flybrain/decoder.py")
        cls.learning_py = py_constants("flybrain/learning.py")
        cls.causality_py = py_constants("flybrain/causality.py")
        cls.missions_py = py_constants("flybrain/missions.py")
        cls.experiment_py = py_constants("flybrain/experiment.py")
        cls.engine_ts = read("frontend/src/sim/engine.ts")
        cls.learning_ts = read("frontend/src/sim/learning.ts")
        cls.causality_ts = read("frontend/src/sim/causality.ts")
        cls.mission_ts = read("frontend/src/sim/mission.ts")

    # ---- MATCH: shared world geometry / sensing -------------------

    def test_world_radius_wind_rays_match(self):
        self.assertEqual(self.world_py["WORLD_RADIUS"],
                         ts_number(self.engine_ts,
                                   r"WORLD_RADIUS = ([\d.]+)", "WORLD_RADIUS"))
        self.assertEqual(list(self.world_py["WIND"]),
                         ts_number_list(self.engine_ts,
                                        r"WIND: Vec3 = \[([^\]]+)\]", "WIND"))
        self.assertEqual(list(self.world_py["RAY_OFFSETS"]),
                         ts_number_list(self.engine_ts,
                                        r"RAY_OFFSETS = \[([^\]]+)\]",
                                        "RAY_OFFSETS"))
        self.assertEqual(self.world_py["RAY_RANGE"],
                         ts_number(self.engine_ts,
                                   r"RAY_RANGE = ([\d.]+)", "RAY_RANGE"))

    def test_terrain_formula_coefficients_match(self):
        # terrain_height (py) vs terrainHeight (ts): same three
        # sinusoids, same flattening ramp. Compare the literal
        # coefficient sequences in source order.
        py = read("flybrain/world.py")
        py_fn = py[py.index("def terrain_height"):]
        py_fn = py_fn[:py_fn.index("\n\n", py_fn.index("return"))]
        ts_fn = self.engine_ts[self.engine_ts.index("function terrainHeight"):]
        ts_fn = ts_fn[:ts_fn.index("\n}", ts_fn.index("return"))]
        strip_comments = lambda s: re.sub(r"//[^\n]*|#[^\n]*", "", s)
        nums = lambda s: [float(x) for x in
                          re.findall(r"\d+\.\d+|\d+", strip_comments(s))]
        # Drop the function-name line artefacts by starting at 'amp'.
        py_nums = nums(py_fn[py_fn.index("amp"):])
        ts_nums = nums(ts_fn[ts_fn.index("amp"):])
        self.assertEqual(py_nums, ts_nums)

    def test_odor_plume_shape_matches(self):
        # Per-source term 1/(1+d2/6.5), downwind stretch 0.45/1.25,
        # vertical weight 2.2 -- identical on both sides. (Pooling
        # differs; see known-mismatch test below.)
        for src, name in ((read("flybrain/world.py"), "world.py"),
                          (self.engine_ts, "engine.ts")):
            for token in ("0.45", "1.25", "2.2", "6.5"):
                self.assertIn(token, src, f"{token} missing from {name}")

    def test_antenna_offset_and_light_levels_match(self):
        # Antennae sit +/-0.22 m lateral; light channel 0.85/0.15.
        self.assertIn("0.22", read("flybrain/world.py"))
        self.assertIn("right[0] * 0.22", self.engine_ts)
        for src in (read("flybrain/world.py"), self.engine_ts):
            self.assertIn("0.85", src)
            self.assertIn("0.15", src)

    def test_spawn_pose_matches(self):
        # Both flies start at (0, 1.6, 6), heading 0.3, vel (0,0,-1).
        py = read("flybrain/world.py")
        self.assertIn("[0.0, 1.6, 6.0]", py)
        self.assertIn("heading: float = 0.3", py)
        self.assertIn("start: Vec3 = [0, 1.6, 6]", self.engine_ts)
        self.assertIn("heading: 0.3", self.engine_ts)

    # ---- MATCH: shared protocol vocabulary ------------------------

    def test_trial_and_mission_ids_match(self):
        self.assertEqual(list(self.causality_py["TRIAL_KINDS"]),
                         ["food", "bitter", "threat", "obstacle"])
        self.assertIn("'food' | 'bitter' | 'threat' | 'obstacle'",
                      self.causality_ts)
        self.assertEqual(list(self.missions_py["MISSION_IDS"]),
                         ["forage", "escape", "choice", "obstacle", "conflict", "chase"])
        self.assertIn("'forage' | 'escape' | 'choice' | 'obstacle' | 'conflict' | 'chase'",
                      self.mission_ts)

    def test_learning_constants_match(self):
        # Rescorla-Wagner alpha/lambda/bias cap: backend owns the
        # weights, frontend IDLE_LEARNING + parser defaults must
        # agree or the panel would show different constants offline.
        self.assertEqual(self.learning_py["ALPHA"], 0.25)
        self.assertEqual(self.learning_py["LAMBDA"], 1.0)
        self.assertEqual(self.learning_py["LEARNED_BIAS_MAX"], 0.18)
        self.assertEqual(
            ts_number(self.learning_ts, r"alpha: ([\d.]+)", "alpha"), 0.25)
        self.assertEqual(
            ts_number(self.learning_ts, r"bias_max: ([\d.]+)", "bias_max"),
            0.18)
        self.assertIn("num(c.alpha, 0.25)", self.learning_ts)
        self.assertIn("num(c.bias_max, 0.18)", self.learning_ts)

    def test_mission_gate_radius_default_matches(self):
        # Backend gates carry radius 1.3; frontend parser defaults a
        # missing radius to 1.3.
        gates = self.missions_py["GATES"]
        self.assertTrue(all(g[2] == 1.3 for g in gates))
        self.assertIn("num(g?.radius, 1.3)", self.mission_ts)

    # ---- KNOWN MISMATCHES (pinned + explained) --------------------

    def test_known_mismatch_vision_ray_down_slope(self):
        """Python rays slope down 0.55; browser rays only 0.06.

        Python was raised 2026-12-28 so placed obstacles at cruise
        altitude register prox at all (see RAY_DOWN_SLOPE comment in
        world.py). The browser fallback never got the same fix, so
        in fallback mode low obstacles are sensed later/never
        compared with live mode. Fixing engine.ts to 0.55 should
        update this test and the honesty text together.
        """
        self.assertEqual(self.world_py["RAY_DOWN_SLOPE"], 0.55)
        slope = ts_number(self.engine_ts,
                          r"hitY = pos\[1\] - t \* ([\d.]+)", "ray slope")
        self.assertEqual(slope, 0.06)
        self.assertNotEqual(self.world_py["RAY_DOWN_SLOPE"], slope)

    def test_known_mismatch_odor_pooling_cap(self):
        """Python pools odor soft-max style capped at ODOR_CAP=0.85;
        browser fallback is clamp(sum) with cap 1.0.

        Consequence: with several foods placed, fallback antennae
        can pin at L=R=1.0 and lose the bilateral gradient that
        Python preserves. Single-food readings also differ slightly
        (Python soft-caps each term). Pinned until engine.ts adopts
        the same pooling.
        """
        self.assertEqual(self.world_py["ODOR_CAP"], 0.85)
        self.assertIn("return clamp(c)", self.engine_ts)
        self.assertNotIn("ODOR_CAP", self.engine_ts)

    def test_known_mismatch_vision_channels(self):
        """Python vision channels add a sector term
        (VISION_HALF_ANGLE=1.6) and looming/threat-side mixing;
        browser channels are the 7 display rays only.

        Consequence: narrow posts between rays, and threat-side
        vision bias, exist in live mode but not in fallback. This
        is a capability gap, not a constant drift; pinned by the
        presence/absence of the sector constant.
        """
        self.assertEqual(self.world_py["VISION_HALF_ANGLE"], 1.6)
        self.assertNotIn("VISION_HALF_ANGLE", self.engine_ts)
        self.assertNotIn("1.6", self.engine_ts.split("sense(")[1]
                         .split("ray_distances")[0])

    def test_escape_thresholds_are_context_specific_not_shared(self):
        """Three different 'escape thresholds' exist on purpose:
        giant-fiber experiment 0.3 (experiment.py), mission escape
        0.18 (missions.py), viewer-trial threat response 0.18
        (causality.py RESPONSE_THRESHOLDS). They measure different
        things; this pins them so nobody 'unifies' them silently
        and changes published latencies. Frontend has none of them:
        it renders backend numbers.
        """
        self.assertEqual(self.experiment_py["ESCAPE_THRESHOLD"], 0.3)
        self.assertEqual(self.missions_py["ESCAPE_THRESHOLD"], 0.18)
        self.assertEqual(
            self.causality_py["RESPONSE_THRESHOLDS"]["threat_escape"], 0.18)
        self.assertEqual(self.experiment_py["TICK_HZ"], 18)

    # ---- Server-only calibration boundary -------------------------

    def test_server_only_constants_stay_server_only(self):
        # Decoder calibration exists once, in Python, and rides
        # /health + tick payloads. If these names/values appear in
        # frontend/src/sim, the calibration has been forked.
        self.assertEqual(self.decoder_py["RATE_INHIBITORY_GAIN"], 0.6)
        self.assertEqual(self.decoder_py["SPIKING_INHIBITORY_GAIN"], 0.6)
        self.assertEqual(self.decoder_py["POPULATION_GAINS"],
                         {"turn": 4.0, "thrust": 14.0, "escape": 7.0,
                          "walk": 6.0, "proboscis_extend": 6.0})
        self.assertEqual(self.decoder_py["BILATERAL_COEFFICIENTS"]
                         ["looming_escape"], 0.55)
        self.assertEqual(self.decoder_py["FILTER_TAU_S"]["escape"], 0.045)
        self.assertEqual(self.decoder_py["FILTER_DEADBAND"]["turn"], 0.004)
        sim_dir = ROOT / "frontend" / "src" / "sim"
        for ts in sim_dir.glob("*.ts"):
            if ts.name.endswith(".test.ts"):
                continue
            src = ts.read_text(encoding="utf-8")
            for name in ("POPULATION_GAINS", "BILATERAL_COEFFICIENTS",
                         "FILTER_TAU_S", "FILTER_DEADBAND",
                         "inhibitory_gain", "RESPONSE_THRESHOLDS"):
                self.assertNotIn(name, src,
                                 f"{name} forked into {ts.name}")


if __name__ == "__main__":
    unittest.main()
