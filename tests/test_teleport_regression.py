"""Teleport / rock-penetration regression (Arc playtest 2026-12-30).

Backend poses were always continuous; the visible teleports came
from (a) collision correction spread over ticks (penetration),
(b) landing snap to food centre + takeoff y-jump, and frontend
timestamp/mock/decorative causes covered in vitest. These tests pin
per-tick displacement bounds and no-penetration in step_body.
"""
import math
import unittest

from flybrain.world import Food, Obstacle, World, step_body, terrain_height

DT = 1 / 18
SENSORY = {"odor": 0.0, "vision_left": 0.0, "vision_center": 0.0,
           "vision_right": 0.0, "looming": 0.0, "taste_sweet": 0.0,
           "taste_bitter": 0.0}
# Max legit per-tick step: speed cap 4.4 + impulse 0.6, vy 1.7,
# plus one capped collision correction 0.30.
MAX_STEP = math.hypot(5.0, 1.7) * DT + 0.30 + 1e-6


class TestNoTeleportNoPenetration(unittest.TestCase):
    def test_flight_into_rock_never_penetrates_or_teleports(self):
        rock = Obstacle(1, [0.0, terrain_height(0, 0), 0.0],
                        0.6, 1.15, "rock")
        w = World(obstacles=[rock], foods=[])
        w.pos = [0.0, rock.pos[1] + 0.8, 3.0]
        w.heading = 0.0  # facing -z, straight at the rock
        w.speed_smooth = 4.4  # escape speed: worst case
        prev = list(w.pos)
        for _ in range(180):
            step_body(w, {"turn": 0.0, "thrust": 1.0, "escape": 1.0,
                          "climb": 0.0}, dict(SENSORY), DT)
            step = math.dist(prev, w.pos)
            self.assertLessEqual(step, MAX_STEP)
            if w.pos[1] < rock.pos[1] + rock.height:
                dh = math.hypot(w.pos[0] - rock.pos[0],
                                w.pos[2] - rock.pos[2])
                self.assertGreaterEqual(dh, rock.radius + 0.16 - 1e-9)
            prev = list(w.pos)

    def test_obstacle_placed_on_fly_eases_out_bounded(self):
        rock = Obstacle(1, [0.0, 0.0, 0.0], 0.6, 2.0, "rock")
        w = World(obstacles=[rock], foods=[])
        w.pos = [0.05, 1.0, 0.0]
        w.heading = math.pi / 2
        w.speed_smooth = 0.45
        prev = list(w.pos)
        for _ in range(30):
            step_body(w, {"turn": 0.0, "thrust": 0.0, "escape": 0.0,
                          "climb": 0.0}, dict(SENSORY), DT)
            self.assertLessEqual(math.dist(prev, w.pos), MAX_STEP)
            prev = list(w.pos)
        self.assertGreaterEqual(
            math.hypot(w.pos[0], w.pos[2]), rock.radius + 0.16)

    def test_landing_and_takeoff_do_not_snap(self):
        food = Food(1, [0.0, terrain_height(0, 0) + 0.32, 0.0], "sugar")
        w = World(obstacles=[], foods=[food])
        w.pos = [0.4, food.pos[1] + 0.2, 0.0]  # 0.45 m from centre
        w.heading = -math.pi / 2
        w.speed_smooth = 0.45
        sensory = dict(SENSORY, odor=0.8, taste_sweet=0.8)
        prev = list(w.pos)
        landed = False
        for _ in range(18 * 8):
            step_body(w, {"turn": 0.0, "thrust": 0.0, "escape": 0.0,
                          "climb": 0.0}, dict(sensory), DT)
            self.assertLessEqual(math.dist(prev, w.pos), MAX_STEP)
            prev = list(w.pos)
            landed = landed or w.landed
        self.assertTrue(landed)


if __name__ == "__main__":
    unittest.main()
