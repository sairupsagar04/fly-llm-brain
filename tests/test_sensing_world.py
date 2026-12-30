"""Fix B (sensing/world) regression tests, live test 2026-12-30.

Defects: odor saturated L=R=1.00 with several foods (gradient
killed); vision-left obstacle not sensed (sparse rays / low top);
no bitter control; sugar produced no feeding state (gustatory
derived from odor > 0.75, unreachable for a single food).

All taste/feeding/proboscis terms are modelled interface terms --
the extract has no gustatory/proboscis neurons -- and the tests
assert they are labelled as such in the components payload.
"""
import math
import unittest

from flybrain.decoder import decode_calibrated
from flybrain.world import (ODOR_CAP, PLACED_OBSTACLE_DIMS, Food,
                            Obstacle, World, channels_from_sensory,
                            sense, step_body, terrain_height)

DT = 1 / 18


def world_with(foods=(), obstacles=(), heading=0.0, pos=(0, 1.6, 6.0)):
    return World(obstacles=list(obstacles), foods=list(foods),
                 pos=list(pos), heading=heading)


def placed_food(dist, off, kind="sugar", heading=0.0):
    x = math.sin(heading + off) * dist
    z = 6.0 - math.cos(heading + off) * dist
    return Food(1, [x, terrain_height(x, z) + 0.32, z], kind)


def placed_obstacle(kind, dist, off):
    radius, height = PLACED_OBSTACLE_DIMS[kind]
    x, z = math.sin(off) * dist, 6.0 - math.cos(off) * dist
    return Obstacle(1, [x, terrain_height(x, z), z], radius, height, kind)


class TestOdorGradient(unittest.TestCase):
    def test_many_foods_never_saturate_and_gradient_survives(self):
        # Before: L=R=1.0000. After: both <= cap, still distinct.
        spots = [(-2.6, -4.6), (5.2, 2.2), (0, 3), (-1, 4), (1, 4),
                 (0, 2)]
        foods = [Food(i, [x, terrain_height(x, z) + 0.32, z])
                 for i, (x, z) in enumerate(spots)]
        s = sense(world_with(foods))
        self.assertLessEqual(max(s["odor_left"], s["odor_right"]),
                             ODOR_CAP)
        self.assertNotAlmostEqual(s["odor_left"], s["odor_right"],
                                  places=3)

    def test_single_food_falloff_and_side_sign(self):
        vals = {}
        for dist in (1.0, 3.5, 5.0):
            for name, off in (("left", -0.6), ("right", 0.6)):
                s = sense(world_with([placed_food(dist, off)]))
                vals[(dist, name)] = s
                self.assertLess(s["odor"], ODOR_CAP)
        # Distance falloff at placement distances.
        self.assertGreater(vals[(1.0, "left")]["odor"],
                           vals[(3.5, "left")]["odor"])
        self.assertGreater(vals[(3.5, "left")]["odor"],
                           vals[(5.0, "left")]["odor"])
        # Gradient sign: food left smells stronger on the left.
        self.assertGreater(vals[(3.5, "left")]["odor_left"],
                           vals[(3.5, "left")]["odor_right"])
        self.assertGreater(vals[(3.5, "right")]["odor_right"],
                           vals[(3.5, "right")]["odor_left"])

    def test_close_food_does_not_pin_antennas_at_cap(self):
        s = sense(world_with([Food(1, [-0.56, 1.28, 5.18], "sugar")]))
        self.assertLess(s["odor_left"], ODOR_CAP)
        self.assertGreater(s["odor_left"], s["odor_right"])


class TestVisionSector(unittest.TestCase):
    def test_left_obstacle_between_rays_is_sensed(self):
        # Post at bearing -0.85 falls between the -1.15/-0.6 rays;
        # before the sector term vision_left was 0.0 at 3 m.
        s = sense(world_with(obstacles=[placed_obstacle("post", 3, -0.85)]))
        self.assertGreater(s["vision_left"], 0.3)
        self.assertLess(s["vision_right"], 0.05)

    def test_low_flower_close_left_is_sensed(self):
        # Before: entry-height check missed it (prox 0.0 at 1.5 m).
        s = sense(world_with(
            obstacles=[placed_obstacle("flower", 1.5, -0.6)]))
        self.assertGreater(s["vision_left"], 0.4)
        self.assertLess(s["vision_right"], 0.05)

    def test_vision_side_sign_symmetric(self):
        left = sense(world_with(
            obstacles=[placed_obstacle("branch", 3, -0.85)]))
        right = sense(world_with(
            obstacles=[placed_obstacle("branch", 3, 0.85)]))
        self.assertGreater(left["vision_left"], left["vision_right"])
        self.assertGreater(right["vision_right"], right["vision_left"])
        self.assertAlmostEqual(left["vision_left"],
                               right["vision_right"], places=6)

    def test_behind_and_default_meadow_not_avoiding(self):
        s = sense(world_with(obstacles=[
            Obstacle(1, [0, 0, 8.5], 0.6, 1.15, "rock")]))
        self.assertEqual(s["prox"], 0.0)
        # Sector term must not make the spawn meadow read AVOIDING.
        self.assertLess(sense(World.fresh())["prox"], 0.52)


class TestBitterAndFeeding(unittest.TestCase):
    def test_bitter_channel_and_turn_away(self):
        for off, expect_sign in ((-0.6, 1), (0.6, -1)):
            food = Food(1, [math.sin(off), 1.28, 6 - math.cos(off)],
                        "bitter")
            s = sense(world_with([food]))
            self.assertGreater(s["taste_bitter"], 0.4)
            self.assertEqual(s["taste_sweet"], 0.0)
            self.assertEqual(s["feeding"], 0.0)
            self.assertEqual(math.copysign(1, s["bitter_side"]),
                             -expect_sign)
            d = decode_calibrated({}, channels_from_sensory(s))
            # Interface bitter term turns away from the bitter side
            # and suppresses proboscis; labelled, not connectome.
            self.assertEqual(
                math.copysign(1, d["components"]["turn"]
                              ["interface_bitter"]), expect_sign)
            self.assertEqual(d["proboscis_extend"], 0.0)
            self.assertIn("not_connectome",
                          d["components"]["proboscis_extend"]["kind"])

    def test_sugar_taste_feeding_and_proboscis(self):
        # Single sugar 0.5 m ahead at fly height: before, gustatory
        # was 0.0 (odor-derived threshold unreachable).
        s = sense(world_with([Food(1, [0, 1.28, 5.5], "sugar")]))
        self.assertGreater(s["taste_sweet"], 0.6)
        self.assertGreater(s["feeding"], 0.3)
        ch = channels_from_sensory(s)
        self.assertEqual(ch["gustatory"], s["taste_sweet"])
        d = decode_calibrated({}, ch)
        self.assertGreater(d["proboscis_extend"], 0.4)
        self.assertGreater(
            d["components"]["proboscis_extend"]["interface_feeding"], 0)

    def test_landing_on_sugar_is_feeding_never_on_bitter(self):
        for kind, expect in (("sugar", "FEEDING"), ("bitter", None)):
            w = world_with([Food(1, [0, 1.28, 5.7], kind)],
                           pos=(0, 1.45, 6.0))
            s = sense(w)
            state = step_body(w, {"turn": 0.0, "thrust": 0.2,
                                  "escape": 0.0, "climb": 0.0}, s, DT)
            if expect:
                self.assertEqual(state, expect)
                self.assertTrue(w.landed)
                self.assertGreater(sense(w)["feeding"], 0.8)
            else:
                self.assertFalse(w.landed)
                self.assertNotEqual(state, "FEEDING")

    def test_session_bitter_mutation_and_payload(self):
        from flybrain.brains import resolve_brain
        from flybrain.connectome import load_connectome
        from flybrain.server import Session
        from pathlib import Path
        spec = resolve_brain(None, None, None, None,
                             root=Path(__file__).parent.parent)
        conn = load_connectome(spec["connections"], spec["neurons"],
                               source_label=spec["source_label"])
        sess = Session(conn, None)
        sess.mutations.put_nowait({"type": "clear_objects"})
        sess.tick(DT)
        w = sess.world
        pos = [w.pos[0] + math.sin(w.heading) * 1.0, 0,
               w.pos[2] - math.cos(w.heading) * 1.0]
        sess.mutations.put_nowait({"type": "place_food", "pos": pos,
                                   "kind": "bitter"})
        p = sess.tick(DT)
        self.assertEqual(p["world"]["foods"][0]["kind"], "bitter")
        self.assertGreater(p["sensory"]["taste_bitter"], 0)
        self.assertIn("proboscis_extend", p["commands"])
        self.assertTrue(any("bitter placed" in e["text"]
                            for e in p["events"]))


if __name__ == "__main__":
    unittest.main()
