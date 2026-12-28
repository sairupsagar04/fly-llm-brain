"""Server-side outdoor world: sense -> connectome -> decoder -> body.

Mirrors the frontend mock engine's sensing formulas (7 analytic vision
rays, bilateral antennae odor with downwind plume stretch, same terrain
height) so live-backend and browser-fallback flies perceive the same
meadow. Steering comes from decoder.decode_calibrated: a connectome
population-mean component plus a labelled bilateral interface term
(``interface_not_connectome_not_biology`` -- the split rides every
payload as ``command_components``), not reflex rules or the MLP.
State derivation (EVADING/FORAGING/...) is labelling for the UI, based
on sensory levels + decoder output; it does not steer.
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field

WIND = (0.55, 0.0, 0.22)
RAY_OFFSETS = (-1.15, -0.6, -0.22, 0.0, 0.22, 0.6, 1.15)
RAY_RANGE = 5.0
# Vision rays fan downward like the lower compound eye (~29 degrees):
# hit height = fly_y - t * RAY_DOWN_SLOPE. The old 0.06 slope meant a
# placed branch (height 0.3) or rock (0.55) at cruise altitude ~1.6 m
# was NEVER sensed -- PROX stayed 0 no matter where it was placed
# (playtest 2026-12-28). With 0.55 plus flight-height placed dims
# (PLACED_OBSTACLE_DIMS) an obstacle placed ahead registers prox.
RAY_DOWN_SLOPE = 0.55
# Placed-obstacle dimensions (radius, height). Heights reach into the
# flight band on purpose: a user-placed obstacle is meant to be
# perceived and avoided, and at the old dims (branch 0.3, rock 0.55,
# flower 0.5) every kind sat below the vision rays at cruise
# altitude. The payload carries these dims, so the frontend mesh
# scales from the same numbers the sensing used.
PLACED_OBSTACLE_DIMS = {
    "rock": (0.6, 1.15), "bush": (0.7, 1.45), "post": (0.16, 1.9),
    "branch": (0.6, 1.15), "flower": (0.35, 0.95), "tree": (0.38, 6.2),
}
WORLD_RADIUS = 30.0
# Collision response (Phase 1): positional push-out is spread over this
# many ticks instead of teleporting in one tick, plus a decaying outward
# velocity impulse. Deep penetration (centre well inside the obstacle)
# uses the larger fraction so the fly cannot get stuck inside.
COLLISION_CORRECTION_TICKS = 3
COLLISION_DEEP_FRACTION = 0.6
COLLISION_IMPULSE_GAIN = 2.0      # impulse speed per metre of penetration
COLLISION_IMPULSE_MAX = 0.6       # m/s cap on the impulse kick
COLLISION_IMPULSE_TAU_S = 0.12    # impulse decay time constant


def _clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def terrain_height(x, z):
    r = math.hypot(x, z)
    amp = _clamp((r - 6) / 14)
    return amp * (0.9 * math.sin(x * 0.14) * math.cos(z * 0.11)
                  + 0.55 * math.sin(x * 0.05 + 1.7) * math.sin(z * 0.07 + 0.4)
                  + 0.25 * math.sin((x + z) * 0.23))


@dataclass
class Obstacle:
    id: int; pos: list; radius: float; height: float; kind: str = "rock"


@dataclass
class Food:
    id: int; pos: list


def default_world():
    obstacles, foods, nid = [], [], 1
    def ob(kind, x, z, radius, height):
        nonlocal nid
        obstacles.append(Obstacle(nid, [x, terrain_height(x, z), z], radius, height, kind)); nid += 1
    for x, z in [(-4.5, -3.2), (-3, -3.5), (-1.5, -3.8), (0, -4), (1.5, -4.2), (3, -4.3)]:
        ob("post", x, z, 0.11, 1.2)
    ob("rock", 3.4, 1.6, 0.55, 0.55); ob("rock", -4.2, 2.8, 0.45, 0.45)
    ob("bush", -3.2, -6.5, 0.65, 0.9); ob("bush", 5.2, 4.2, 0.7, 0.95)
    ob("tree", -9.5, -8.5, 0.34, 6.2); ob("tree", 10.5, -7, 0.38, 6.6)
    ob("branch", 1.2, 4.6, 0.55, 0.35); ob("flower", -1.8, 3.2, 0.3, 0.55)
    for x, z in [(-2.6, -4.6), (5.2, 2.2)]:
        foods.append(Food(nid, [x, terrain_height(x, z) + 0.32, z])); nid += 1
    return obstacles, foods


@dataclass
class World:
    obstacles: list = field(default_factory=list)
    foods: list = field(default_factory=list)
    threat: list | None = None
    threat_until: float = 0.0
    light_on: bool = True
    pos: list = field(default_factory=lambda: [0.0, 1.6, 6.0])
    vel: list = field(default_factory=lambda: [0.0, 0.0, -1.0])
    heading: float = 0.3
    pitch: float = 0.0
    roll: float = 0.0
    turn_rate: float = 0.0
    speed_smooth: float = 1.6
    vy_smooth: float = 0.0
    wing_speed: float = 1.0
    time: float = 0.0
    tick: int = 0
    landed: bool = False
    takeoff_at: float = 0.0
    state: str = "CRUISING"
    next_id: int = 1000
    rng: random.Random = field(default_factory=lambda: random.Random(11))
    # Collision smoothing state: queued positional correction (xz metres)
    # still to apply, ticks left to spread it over, and decaying impulse
    # velocity (xz m/s). All zero when not in contact.
    pending_correction: list = field(default_factory=lambda: [0.0, 0.0])
    pending_correction_ticks: int = 0
    impulse_vel: list = field(default_factory=lambda: [0.0, 0.0])

    @classmethod
    def fresh(cls):
        obstacles, foods = default_world()
        return cls(obstacles=obstacles, foods=foods)

    def clear_objects(self) -> dict:
        """Remove every food/obstacle/threat; return what was cleared.

        Backs the ``clear_objects`` mutation (playtest: Reset kept
        placed objects and there was no way to clear the world).
        Fly pose/state are untouched -- this clears objects only.
        """
        cleared = {"foods": len(self.foods),
                   "obstacles": len(self.obstacles),
                   "threat": 1 if self.threat else 0}
        self.foods = []
        self.obstacles = []
        self.threat = None
        self.threat_until = 0.0
        return cleared

    def object_counts(self) -> dict:
        threat = 1 if (self.threat and self.time < self.threat_until) else 0
        return {"foods": len(self.foods), "obstacles": len(self.obstacles),
                "threat": threat,
                "total": len(self.foods) + len(self.obstacles) + threat}


def _odor_at(point, foods):
    c = 0.0
    for f in foods:
        dx, dy, dz = point[0] - f.pos[0], point[1] - f.pos[1], point[2] - f.pos[2]
        along = dx * WIND[0] + dz * WIND[2]
        stretch = 0.45 if along > 0 else 1.25
        d2 = (dx * dx + dz * dz) * stretch + dy * dy * 2.2
        c += 1.0 / (1.0 + d2 / 6.5)
    return _clamp(c)


def sense(world: World) -> dict:
    pos, heading = world.pos, world.heading
    rays = []
    for off in RAY_OFFSETS:
        dx, dz = math.sin(heading + off), -math.cos(heading + off)
        best = math.inf
        for o in world.obstacles:
            ox, oz = o.pos[0] - pos[0], o.pos[2] - pos[2]
            tca = ox * dx + oz * dz
            if tca < 0:
                continue
            d2 = ox * ox + oz * oz - tca * tca
            r = o.radius + 0.15
            if d2 > r * r:
                continue
            t = tca - math.sqrt(r * r - d2)
            if t < 0 or t > RAY_RANGE:
                continue
            # Vertical extent at the hit point: downward-fanning
            # compound-eye ray (RAY_DOWN_SLOPE) vs obstacle top.
            if pos[1] - t * RAY_DOWN_SLOPE > o.pos[1] + o.height + 0.1:
                continue
            best = min(best, t)
        rays.append(best)
    prox = lambda d: _clamp(1 - d / RAY_RANGE) if math.isfinite(d) else 0.0
    rx, rz = math.cos(heading), math.sin(heading)
    odor_left = _odor_at([pos[0] - rx * 0.22, pos[1], pos[2] - rz * 0.22], world.foods)
    odor_right = _odor_at([pos[0] + rx * 0.22, pos[1], pos[2] + rz * 0.22], world.foods)
    looming = 0.0
    threat_side = 0.0  # -1 threat on left, +1 on right (bearing)
    if world.threat and world.time < world.threat_until:
        d = math.dist(pos, world.threat)
        looming = _clamp((4.2 - d) / 4.2)
        bearing = math.atan2(world.threat[0] - pos[0],
                             -(world.threat[2] - pos[2]))
        diff = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
        threat_side = _clamp(diff / 1.2, -1.0, 1.0)
    ground = _clamp(1 - (pos[1] - terrain_height(pos[0], pos[2])) / 2.2)
    vision_left = max(prox(rays[0]), prox(rays[1]), prox(rays[2]) * 0.8,
                      looming * _clamp(-threat_side + 0.35))
    vision_center = max(prox(rays[2]), prox(rays[3]), prox(rays[4]))
    vision_right = max(prox(rays[6]), prox(rays[5]), prox(rays[4]) * 0.8,
                       looming * _clamp(threat_side + 0.35))
    return {
        "vision_left": vision_left,
        "threat_side": threat_side,
        "vision_center": vision_center,
        "vision_right": vision_right,
        # Single proximity number for HUD/tests: strongest vision
        # channel. Placed-obstacle causality is asserted on this.
        "prox": max(vision_left, vision_center, vision_right),
        "looming": looming,
        "odor_left": odor_left, "odor_right": odor_right,
        "odor": max(odor_left, odor_right),
        "ground": ground,
        "light": 0.85 if world.light_on else 0.15,
        "ray_distances": [None if math.isinf(d) else round(d, 3) for d in rays],
    }


def channels_from_sensory(s: dict) -> dict:
    """Sensory dict -> connectome channel injection.

    Tonic vision_center from light keeps flight drive alive in cruise
    (a stated modelling choice, not a measurement); gustatory rises
    only at very close odor range (contact chemoreception proxy).
    """
    return {
        "vision_left": s["vision_left"],
        "vision_center": max(s["vision_center"], s["light"] * 0.3),
        "vision_right": s["vision_right"],
        "looming": s["looming"],
        "odor_left": s["odor_left"],
        "odor_right": s["odor_right"],
        "gustatory": _clamp((s["odor"] - 0.75) * 4),
        "mechanosensory": _clamp(s["looming"] * 0.5),
    }


def step_body(world: World, commands: dict, sensory: dict, dt: float) -> str:
    """Integrate one tick from decoder commands. Returns flight state label."""
    world.time += dt
    world.tick += 1
    if world.landed:
        world.wing_speed = 0.06
        world.vel = [0.0, 0.0, 0.0]
        world.pending_correction = [0.0, 0.0]
        world.pending_correction_ticks = 0
        world.impulse_vel = [0.0, 0.0]
        if world.time >= world.takeoff_at:
            world.landed = False
            world.pos[1] += 0.35
            world.turn_rate = 1.0  # ease away, no instant flip
        world.state = "LANDED"
        return world.state
    turn = commands["turn"] * 1.9  # rad/s at full opponent difference
    # soft world bound (steering home is body physics, not a reflex rule
    # overriding the connectome: it only acts outside the meadow radius)
    if math.hypot(world.pos[0], world.pos[2]) > WORLD_RADIUS - 4:
        home = math.atan2(-world.pos[0], world.pos[2])
        diff = (home - world.heading + math.pi) % (2 * math.pi) - math.pi
        turn += diff * 1.0
    # stability: accel-limited, damped turn/speed/vy (no tick-rate flipping)
    desired = _clamp(turn, -2.2, 2.2)
    limited = world.turn_rate + _clamp(desired - world.turn_rate, -7 * dt, 7 * dt)
    world.turn_rate += (limited - world.turn_rate) * min(1.0, 1 - math.exp(-7 * dt) + 0.35)
    turn = world.turn_rate
    world.heading = math.atan2(math.sin(world.heading + turn * dt),
                               math.cos(world.heading + turn * dt))
    speed_t = 0.7 + commands["thrust"] * 2.2 + commands["escape"] * 2.2
    world.speed_smooth += (_clamp(speed_t, 0.45, 4.4) - world.speed_smooth) * (1 - math.exp(-5 * dt))
    speed = world.speed_smooth
    ground_y = terrain_height(world.pos[0], world.pos[2])
    cruise_y = ground_y + 1.7
    vy = commands["climb"] * 1.2 + _clamp((cruise_y - world.pos[1]) * 0.8, -0.9, 0.9)
    if sensory["odor"] > 0.55:  # descend toward food when odor is strong
        vy = min(vy, -0.35)
    clearance = world.pos[1] - ground_y
    if clearance < 0.85 and sensory["odor"] <= 0.55:
        vy = max(vy, _clamp((0.85 - clearance) * 2.4, 0.35, 1.25))
    world.vy_smooth += (_clamp(vy, -1.15, 1.7) - world.vy_smooth) * (1 - math.exp(-6 * dt))
    vy = world.vy_smooth
    fx, fz = math.sin(world.heading), -math.cos(world.heading)
    # Decaying collision impulse rides on top of flight velocity and is
    # reported in vel, so the payload velocity matches actual motion.
    world.vel = [fx * speed + world.impulse_vel[0], vy,
                 fz * speed + world.impulse_vel[1]]
    world.pos = [world.pos[0] + world.vel[0] * dt,
                 world.pos[1] + vy * dt,
                 world.pos[2] + world.vel[2] * dt]
    impulse_decay = math.exp(-dt / COLLISION_IMPULSE_TAU_S)
    world.impulse_vel = [world.impulse_vel[0] * impulse_decay,
                         world.impulse_vel[1] * impulse_decay]
    new_ground = terrain_height(world.pos[0], world.pos[2])  # new xz, not old
    world.pos[1] = _clamp(world.pos[1], new_ground + 0.38, new_ground + 7)
    # Collision response (Phase 1): the old code teleported pos by the
    # full push-out in one tick. Now the correction is queued and spread
    # in equal installments over COLLISION_CORRECTION_TICKS ticks, plus
    # a capped outward velocity impulse. New penetration tops the queue
    # up only by the shortfall the queued remainder does not already
    # cover; deep penetration applies COLLISION_DEEP_FRACTION at once
    # so the fly cannot remain stuck near an obstacle centre.
    for o in world.obstacles:
        dx, dz = world.pos[0] - o.pos[0], world.pos[2] - o.pos[2]
        dh = math.hypot(dx, dz)
        if dh < o.radius + 0.16 and world.pos[1] < o.pos[1] + o.height:
            push = o.radius + 0.18 - dh
            nx, nz = (dx / dh, dz / dh) if dh > 0.001 else (1.0, 0.0)
            queued_along = (world.pending_correction[0] * nx
                            + world.pending_correction[1] * nz)
            shortfall = push - queued_along
            if shortfall > 0:
                world.pending_correction[0] += nx * shortfall
                world.pending_correction[1] += nz * shortfall
                world.pending_correction_ticks = max(
                    world.pending_correction_ticks,
                    COLLISION_CORRECTION_TICKS)
            impulse_along = (world.impulse_vel[0] * nx
                             + world.impulse_vel[1] * nz)
            impulse_target = min(COLLISION_IMPULSE_MAX,
                                 COLLISION_IMPULSE_GAIN * push)
            if impulse_along < impulse_target:
                kick = impulse_target - impulse_along
                world.impulse_vel[0] += nx * kick
                world.impulse_vel[1] += nz * kick
            if dh < 0.5 * (o.radius + 0.16):
                deep = COLLISION_DEEP_FRACTION * push
                world.pos[0] += nx * deep
                world.pos[2] += nz * deep
                world.pending_correction[0] -= nx * deep
                world.pending_correction[1] -= nz * deep
    if world.pending_correction_ticks > 0:
        ticks_left = world.pending_correction_ticks
        step = [world.pending_correction[0] / ticks_left,
                world.pending_correction[1] / ticks_left]
        world.pos[0] += step[0]
        world.pos[2] += step[1]
        world.pending_correction[0] -= step[0]
        world.pending_correction[1] -= step[1]
        world.pending_correction_ticks -= 1
        if world.pending_correction_ticks == 0:
            world.pending_correction = [0.0, 0.0]
    # landing on food
    for f in world.foods:
        if math.dist(world.pos, f.pos) < 0.5 and sensory["odor"] > 0.6:
            world.landed = True
            world.takeoff_at = world.time + 3.0
            world.pos = [f.pos[0], f.pos[1] + 0.22, f.pos[2]]
            world.state = "LANDED"
            return world.state
    att = 1 - math.exp(-6 * dt)
    world.pitch += (_clamp(-vy * 0.24 - (speed - 1.6) * 0.04, -0.42, 0.42) - world.pitch) * att
    world.roll += (_clamp(-turn * 0.26, -0.6, 0.6) - world.roll) * att
    world.wing_speed = _clamp(0.45 + speed * 0.22 + commands["escape"] * 0.5, 0.3, 1.6)
    prox_max = max(sensory["vision_left"], sensory["vision_center"],
                   sensory["vision_right"])
    # Phase 2 calibrated escape scale: looming=1 commands ~0.8 raw,
    # a spawned threat (looming ~0.59) clears 0.3 filtered within a
    # few ticks. 0.18 keeps EVADING a real escape, not readout noise
    # (the old 0.04 threshold matched the uncalibrated ~0.06 readout).
    if sensory["looming"] > 0.32 and commands["escape"] > 0.18:
        world.state = "EVADING"
    elif prox_max > 0.52:
        world.state = "AVOIDING"
    elif sensory["odor"] > 0.12:
        world.state = "FORAGING"
    else:
        world.state = "CRUISING"
    return world.state
