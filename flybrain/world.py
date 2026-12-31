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
# Odor pooling cap (fix B, live test 2026-12-30): per-antenna odor
# used to be clamp(sum of per-food terms), so the 2 default foods
# plus a few placed ones pinned L=R=1.00 and the bilateral gradient
# the decoder steers on vanished. Sources now pool soft-max style,
# cap * (1 - prod(1 - a_i/cap)): a single food reads exactly as
# before (decoder calibration untouched), many foods asymptote to
# ODOR_CAP < 1, and L/R stay distinct because each antenna pools its
# own terms. Each term is first soft-capped (a/(1+a*(1/cap-1))) so
# even one very close source cannot pin an antenna at the cap.
# Modelled sensing, not a measured plume.
ODOR_CAP = 0.85
# Compound-eye sector sensing (fix B): the 7 display rays are sparse
# (0.38-0.55 rad apart), so a narrow post -- or a low flower whose
# top the descending ray only reaches inside its radius -- fell
# between rays and was not sensed at all (vision-left obstacle
# invisible in the live test). Channels therefore also take an
# analytic sector term per obstacle out to this half-angle (~92
# degrees, compound-eye-like), weighted into L/C/R by bearing; the
# 7 rays stay as the display/sightline readout. Sign convention:
# bearing diff < 0 is the fly's left (heading 0 faces -z, left is
# -x), diff > 0 is right -- asserted symmetric in tests.
VISION_HALF_ANGLE = 1.6
# Gustatory taste (fix B): contact chemoreception proxy, modelled.
# Sweet/bitter rise only near a source of that kind (tarsal/proboscis
# taste is contact-range in the animal; 2 m here is a stated
# modelling choice so an approaching fly tastes before it lands).
# The old gustatory channel derived from odor > 0.75, which a single
# food at cruise height never reaches (max ~0.62), so it never
# fired. Feeding is the proboscis-extension drive near sugar,
# suppressed by bitter; both are labelled modelled in the payload
# components (gustatory pool = taste intensity only; no
# sweet/bitter valence in annotations, no proboscis motor pool).
TASTE_RANGE = 2.0
FEEDING_RANGE = 0.9
FOOD_KINDS = ("sugar", "bitter")
# Collision response: swept substep clamp to the obstacle boundary
# (no penetration, no tunnelling) plus a decaying outward impulse.
# The old spread-over-3-ticks correction let the fly visibly pass
# INTO/THROUGH rocks for several ticks (Arc playtest 2026-12-30).
# A correction larger than COLLISION_MAX_CORRECTION_M in one tick
# only happens when an obstacle is placed on top of the fly; that
# case still eases out over ticks instead of teleporting.
COLLISION_CORRECTION_TICKS = 3
COLLISION_DEEP_FRACTION = 0.6
COLLISION_MAX_CORRECTION_M = 0.30
COLLISION_SUBSTEP_M = 0.05  # max travel per collision substep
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
    id: int; pos: list; kind: str = "sugar"  # "sugar" | "bitter"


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
    landed_kind: str = ""  # food kind landed on ("sugar" -> FEEDING)
    takeoff_at: float = 0.0
    state: str = "CRUISING"
    next_id: int = 1000
    # Deterministic replay seed (round 2): every stochastic choice
    # that belongs to the world draws from rng seeded here, never
    # from wall clock / global random. Default 11 preserves the
    # historical deterministic behaviour.
    seed: int = 11
    rng: random.Random = field(init=False, repr=False)
    # Chase-the-dot stimulus (client-placeable): a small moving
    # visual target. Position/velocity are stimulus state only;
    # sensing turns it into vision channels, nothing steers to it
    # except the normal pipeline.
    moving_dot: list | None = None
    moving_dot_vel: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    moving_dot_turn: float = 0.0  # rad/s velocity rotation (orbit)
    # Collision smoothing state: queued positional correction (xz metres)
    # still to apply, ticks left to spread it over, and decaying impulse
    # velocity (xz m/s). All zero when not in contact.
    pending_correction: list = field(default_factory=lambda: [0.0, 0.0])
    pending_correction_ticks: int = 0
    impulse_vel: list = field(default_factory=lambda: [0.0, 0.0])

    def __post_init__(self):
        self.seed = int(self.seed)
        self.rng = random.Random(self.seed)

    def reseed(self, seed: int):
        """Reset the world RNG from an explicit replay seed."""
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        return self.seed

    @classmethod
    def fresh(cls, seed: int = 11):
        obstacles, foods = default_world()
        return cls(obstacles=obstacles, foods=foods, seed=int(seed))

    def clear_objects(self) -> dict:
        """Remove every food/obstacle/threat; return what was cleared.

        Backs the ``clear_objects`` mutation (playtest: Reset kept
        placed objects and there was no way to clear the world).
        Fly pose/state are untouched -- this clears objects only.
        """
        cleared = {"foods": len(self.foods),
                   "obstacles": len(self.obstacles),
                   "threat": 1 if self.threat else 0,
                   "moving_dot": 1 if self.moving_dot else 0}
        self.foods = []
        self.obstacles = []
        self.threat = None
        self.threat_until = 0.0
        self.moving_dot = None
        self.moving_dot_vel = [0.0, 0.0, 0.0]
        self.moving_dot_turn = 0.0
        return cleared

    def object_counts(self) -> dict:
        threat = 1 if (self.threat and self.time < self.threat_until) else 0
        return {"foods": len(self.foods), "obstacles": len(self.obstacles),
                "threat": threat,
                "total": len(self.foods) + len(self.obstacles) + threat}


def _odor_at(point, foods):
    """Pooled odor at one antenna; see ODOR_CAP. Both sugar and
    bitter sources emit a plume (the fly approaches, then tastes);
    valence is decided by the gustatory channels, not the plume."""
    survive = 1.0
    for f in foods:
        dx, dy, dz = point[0] - f.pos[0], point[1] - f.pos[1], point[2] - f.pos[2]
        along = dx * WIND[0] + dz * WIND[2]
        stretch = 0.45 if along > 0 else 1.25
        d2 = (dx * dx + dz * dz) * stretch + dy * dy * 2.2
        a = 1.0 / (1.0 + d2 / 6.5)
        a = a / (1.0 + a * (1.0 / ODOR_CAP - 1.0))  # soft-cap < cap
        survive *= max(0.0, 1.0 - a / ODOR_CAP)
    return ODOR_CAP * (1.0 - survive)


def _taste(world: World):
    """(taste_sweet, taste_bitter, bitter_side, feeding), modelled.

    Nearest source of each kind sets its taste level by distance;
    bitter_side is that source's bearing (-1 left .. +1 right, same
    convention as threat_side) so the decoder can turn away.
    Feeding (proboscis drive) needs sugar within FEEDING_RANGE and
    is suppressed by bitter; landed on sugar it saturates.
    """
    sweet = bitter = 0.0
    bitter_side = 0.0
    d_sugar = math.inf
    for f in world.foods:
        d = math.dist(world.pos, f.pos)
        level = _clamp(1.0 - d / TASTE_RANGE)
        if getattr(f, "kind", "sugar") == "bitter":
            if level > bitter:
                bitter = level
                bearing = math.atan2(f.pos[0] - world.pos[0],
                                     -(f.pos[2] - world.pos[2]))
                diff = (bearing - world.heading + math.pi) \
                    % (2 * math.pi) - math.pi
                bitter_side = _clamp(diff / 1.2, -1.0, 1.0)
        else:
            sweet = max(sweet, level)
            d_sugar = min(d_sugar, d)
    feeding = _clamp(1.0 - d_sugar / FEEDING_RANGE) * (1.0 - bitter) \
        if math.isfinite(d_sugar) else 0.0
    if world.landed and world.landed_kind == "sugar":
        feeding = max(feeding, 0.9 * (1.0 - bitter))
    return sweet, bitter, bitter_side, feeding


def _vertical_factor(pos_y, top):
    """Collision relevance by clearance over an obstacle's top.

    Full weight when the top is within 0.35 m of flight height,
    fading to 0.1 when it is ~1.15 m below: the descending eye
    sees a low branch on the ground, but it is not an avoidance
    obstacle at cruise altitude (without this, the default meadow
    branch read prox 0.58 and the fly spawned in AVOIDING, and a
    low flower 3.3 m left outweighed a looming threat on the right).
    """
    return _clamp(1.0 - max(0.0, (pos_y - 0.35) - top) / 0.8,
                  0.1, 1.0)


def sense(world: World) -> dict:
    pos, heading = world.pos, world.heading
    rays, ray_prox = [], []
    for off in RAY_OFFSETS:
        dx, dz = math.sin(heading + off), -math.cos(heading + off)
        best, best_prox = math.inf, 0.0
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
            # Vertical extent: the downward-fanning ray may enter
            # the cylinder above a low obstacle's top and only
            # descend to it inside the radius (low flower at close
            # range was missed by the entry-height check). The hit
            # is where the ray reaches the top, if that is still
            # inside the cylinder span.
            top = o.pos[1] + o.height + 0.1
            if pos[1] - t * RAY_DOWN_SLOPE > top:
                t_top = (pos[1] - top) / RAY_DOWN_SLOPE
                if t_top > tca + math.sqrt(r * r - d2) \
                        or t_top > RAY_RANGE:
                    continue
                t = t_top
            best = min(best, t)
            best_prox = max(best_prox, _clamp(1 - t / RAY_RANGE)
                            * _vertical_factor(pos[1],
                                               o.pos[1] + o.height))
        rays.append(best)
        ray_prox.append(best_prox)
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
    # Moving dot: bearing/distance -> vision channels at 0.25
    # weight (full weight read as an obstacle and the fly avoided
    # it -- measured chase timeout) plus the scented-lure odor
    # below. No looming. Strength fades by 6 m; side split uses
    # the same bearing convention as threat_side.
    dot_strength = 0.0; dot_side = 0.0; dot_distance = None
    if world.moving_dot:
        dot_distance = math.dist(pos, world.moving_dot)
        dot_strength = _clamp((6.0 - dot_distance) / 6.0)
        bearing = math.atan2(world.moving_dot[0] - pos[0],
                             -(world.moving_dot[2] - pos[2]))
        diff = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
        dot_side = _clamp(diff / 1.2, -1.0, 1.0)
    if world.moving_dot:
        # Scented lure (modelled, labelled): vision alone reads as
        # an obstacle to avoid (measured chase timeout), so the dot
        # also emits a bilateral odor plume like sugar. Steering
        # still goes through the normal odor pipeline/interface.
        dot_odor = dot_strength * 0.9
        odor_left = max(odor_left,
                        dot_odor * _clamp(-dot_side + 0.5))
        odor_right = max(odor_right,
                         dot_odor * _clamp(dot_side + 0.5))
    ground = _clamp(1 - (pos[1] - terrain_height(pos[0], pos[2])) / 2.2)
    vision_left = max(ray_prox[0], ray_prox[1], ray_prox[2] * 0.8,
                      looming * _clamp(-threat_side + 0.35),
                      dot_strength * 0.25 * _clamp(-dot_side + 0.35))
    vision_center = max(ray_prox[2], ray_prox[3], ray_prox[4],
                        dot_strength * 0.25 * _clamp(1.0 - abs(dot_side)))
    vision_right = max(ray_prox[6], ray_prox[5], ray_prox[4] * 0.8,
                       looming * _clamp(threat_side + 0.35),
                       dot_strength * 0.25 * _clamp(dot_side + 0.35))
    # Sector term (see VISION_HALF_ANGLE): every obstacle inside the
    # compound-eye half-angle contributes distance proximity weighted
    # into L/C/R by bearing, so nothing falls between the 7 rays.
    # Vertical reach uses the same descending-ray geometry: a low
    # obstacle counts from where the ray reaches its top.
    for o in world.obstacles:
        ox, oz = o.pos[0] - pos[0], o.pos[2] - pos[2]
        dist_xz = math.hypot(ox, oz)
        bearing = math.atan2(ox, -oz)
        diff = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
        alpha = math.atan2(o.radius + 0.15, max(dist_xz, 0.05))
        if abs(diff) > VISION_HALF_ANGLE + alpha:
            continue
        edge = max(0.0, dist_xz - (o.radius + 0.15))
        top = o.pos[1] + o.height + 0.1
        if pos[1] > top:
            t_top = (pos[1] - top) / RAY_DOWN_SLOPE
            if t_top > dist_xz + o.radius + 0.15:
                continue  # ray passes over it entirely
            edge = max(edge, t_top)
        if edge > RAY_RANGE:
            continue
        p = prox(edge) * _vertical_factor(pos[1], o.pos[1] + o.height)
        # Peripheral falloff past the outermost display ray.
        p *= _clamp(1.0 - (abs(diff) - 1.15) / 0.6, 0.25, 1.0)
        w_left = _clamp((-diff - 0.05) / 0.55)
        w_right = _clamp((diff - 0.05) / 0.55)
        w_center = _clamp(1.0 - abs(diff) / 0.6)
        vision_left = max(vision_left, p * w_left)
        vision_right = max(vision_right, p * w_right)
        vision_center = max(vision_center, p * w_center)
    taste_sweet, taste_bitter, bitter_side, feeding = _taste(world)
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
        # Gustatory channels (modelled contact taste; see _taste).
        "taste_sweet": taste_sweet, "taste_bitter": taste_bitter,
        "bitter_side": bitter_side, "feeding": feeding,
        "moving_dot_strength": dot_strength,
        "moving_dot_side": dot_side,
        "moving_dot_distance_m": dot_distance,
        "ground": ground,
        "light": 0.85 if world.light_on else 0.15,
        "ray_distances": [None if math.isinf(d) else round(d, 3) for d in rays],
    }


def channels_from_sensory(s: dict) -> dict:
    """Sensory dict -> connectome channel injection.

    Tonic vision_center from light keeps flight drive alive in cruise
    (a stated modelling choice, not a measurement). Gustatory is
    taste INTENSITY, max(sweet, bitter): the MaleCNS extract's 211
    gustatory-class neurons are driven as one pool, but MaleCNS
    annotations carry no sweet/bitter valence for these types, so
    valence (approach/proboscis vs rejection) stays in the decoder's
    labelled interface terms via taste_sweet/taste_bitter/
    bitter_side/feeding. The old gustatory derived from odor > 0.75
    never fired for a single food (fix B).
    """
    return {
        "vision_left": s["vision_left"],
        "vision_center": max(s["vision_center"], s["light"] * 0.3),
        "vision_right": s["vision_right"],
        "looming": s["looming"],
        "odor_left": s["odor_left"],
        "odor_right": s["odor_right"],
        "gustatory": max(s.get("taste_sweet", 0.0),
                         s.get("taste_bitter", 0.0)),
        "taste_sweet": s.get("taste_sweet", 0.0),
        "taste_bitter": s.get("taste_bitter", 0.0),
        "bitter_side": s.get("bitter_side", 0.0),
        "feeding": s.get("feeding", 0.0),
        "mechanosensory": _clamp(s["looming"] * 0.5),
    }


def step_body(world: World, commands: dict, sensory: dict, dt: float) -> str:
    """Integrate one tick from decoder commands. Returns flight state label."""
    world.time += dt
    world.tick += 1
    if world.moving_dot:
        # Fixed-step stimulus motion (dt is the caller's fixed
        # 1/18 s in live/replay mode); bounce inside the meadow.
        if world.moving_dot_turn:
            a = world.moving_dot_turn * dt
            vx, vz = world.moving_dot_vel[0], world.moving_dot_vel[2]
            world.moving_dot_vel[0] = vx * math.cos(a) - vz * math.sin(a)
            world.moving_dot_vel[2] = vx * math.sin(a) + vz * math.cos(a)
        world.moving_dot = [world.moving_dot[i]
                            + world.moving_dot_vel[i] * dt
                            for i in range(3)]
        for axis in (0, 2):
            if abs(world.moving_dot[axis]) > WORLD_RADIUS - 4:
                world.moving_dot[axis] = math.copysign(
                    WORLD_RADIUS - 4, world.moving_dot[axis])
                world.moving_dot_vel[axis] *= -1
        world.moving_dot[1] = _clamp(
            world.moving_dot[1],
            terrain_height(world.moving_dot[0],
                           world.moving_dot[2]) + 0.4,
            terrain_height(world.moving_dot[0],
                           world.moving_dot[2]) + 4.0)
    if world.landed:
        world.wing_speed = 0.06
        world.vel = [0.0, 0.0, 0.0]
        world.pending_correction = [0.0, 0.0]
        world.pending_correction_ticks = 0
        world.impulse_vel = [0.0, 0.0]
        if world.time >= world.takeoff_at:
            world.landed = False
            world.landed_kind = ""
            world.vy_smooth = 0.9  # climb out; +0.35 y-jump teleported
            world.turn_rate = 1.0  # ease away, no instant flip
        # Landed on sugar is the feeding state (proboscis extended,
        # sensory.feeding ~0.9); the frontend maps FEEDING to its
        # LANDED pill. Modelled label, not a connectome readout.
        world.state = "FEEDING" if world.landed_kind == "sugar" \
            else "LANDED"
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
    if sensory.get("taste_sweet", 0.0) > 0.35 and \
            sensory.get("taste_bitter", 0.0) < 0.4:
        # Modelled body physics: tasting sugar slows the approach
        # so landing is physically possible. (Since 2026-12-31 the
        # gustatory pool also raises connectome thrust near food;
        # without this the fly overshoots the 0.55 m landing radius
        # and circles -- measured forage-mission timeout.)
        speed_t *= 0.55
    world.speed_smooth += (_clamp(speed_t, 0.45, 4.4) - world.speed_smooth) * (1 - math.exp(-5 * dt))
    speed = world.speed_smooth
    ground_y = terrain_height(world.pos[0], world.pos[2])
    cruise_y = ground_y + 1.7
    vy = commands["climb"] * 1.2 + _clamp((cruise_y - world.pos[1]) * 0.8, -0.9, 0.9)
    bitter_dominant = sensory.get("taste_bitter", 0.0) > 0.4 and \
        sensory.get("taste_bitter", 0.0) >= sensory.get("taste_sweet", 0.0)
    if sensory["odor"] > 0.55 and not bitter_dominant:
        vy = min(vy, -0.35)  # descend toward food when odor is strong
    if bitter_dominant:
        vy = max(vy, 0.5)  # tasted bitter: climb away, do not land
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
    # Substepped integration with boundary clamp: travel per substep
    # <= COLLISION_SUBSTEP_M, and every substep ends outside every
    # obstacle cylinder the fly is below the top of -- so the fly
    # slides around rocks instead of penetrating/tunnelling, and
    # per-tick displacement stays bounded by speed*dt + one capped
    # correction (no teleport step).
    travel = math.hypot(world.vel[0], world.vel[1], world.vel[2]) * dt
    substeps = max(1, math.ceil(travel / COLLISION_SUBSTEP_M))
    sdt = dt / substeps
    correction_budget = COLLISION_MAX_CORRECTION_M  # per tick total
    for _ in range(substeps):
        world.pos = [world.pos[0] + world.vel[0] * sdt,
                     world.pos[1] + vy * sdt,
                     world.pos[2] + world.vel[2] * sdt]
        new_ground = terrain_height(world.pos[0], world.pos[2])
        world.pos[1] = _clamp(world.pos[1], new_ground + 0.38,
                              new_ground + 7)
        for o in world.obstacles:
            dx, dz = world.pos[0] - o.pos[0], world.pos[2] - o.pos[2]
            dh = math.hypot(dx, dz)
            boundary = o.radius + 0.18
            if dh < boundary and world.pos[1] < o.pos[1] + o.height:
                nx, nz = (dx / dh, dz / dh) if dh > 0.001 else (-fx, -fz)
                push = boundary - dh
                applied = min(push, correction_budget)
                correction_budget -= applied
                world.pos[0] += nx * applied
                world.pos[2] += nz * applied
                if push > applied:
                    # Obstacle placed on the fly: queue the rest,
                    # eased out below over following ticks.
                    world.pending_correction[0] += nx * (push - applied)
                    world.pending_correction[1] += nz * (push - applied)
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
    impulse_decay = math.exp(-dt / COLLISION_IMPULSE_TAU_S)
    world.impulse_vel = [world.impulse_vel[0] * impulse_decay,
                         world.impulse_vel[1] * impulse_decay]
    if world.pending_correction_ticks > 0:
        # Eased remainder (placed-on-fly case only), capped per tick
        # so even this never teleports.
        step = [world.pending_correction[0]
                / world.pending_correction_ticks,
                world.pending_correction[1]
                / world.pending_correction_ticks]
        step_len = math.hypot(*step)
        cap = min(COLLISION_MAX_CORRECTION_M, correction_budget)
        if step_len > cap:
            f = cap / step_len if cap > 0 else 0.0
            step = [step[0] * f, step[1] * f]
        world.pos[0] += step[0]
        world.pos[2] += step[1]
        world.pending_correction[0] -= step[0]
        world.pending_correction[1] -= step[1]
        world.pending_correction_ticks -= 1
        if world.pending_correction_ticks == 0:
            world.pending_correction = [0.0, 0.0]
    # Landing on sugar only: taste, not odor, gates it (odor > 0.6
    # was unreachable for a single food at cruise height, so sugar
    # never produced a feeding state -- fix B). Bitter never lands.
    for f in world.foods:
        if getattr(f, "kind", "sugar") != "sugar":
            continue
        if math.dist(world.pos, f.pos) < 0.55 \
                and sensory.get("taste_sweet", 0.0) > 0.35 \
                and not bitter_dominant:
            world.landed = True
            world.landed_kind = "sugar"
            world.takeoff_at = world.time + 3.0
            # Land in place: snapping to the food centre moved
            # the fly up to 0.55 m in one tick (teleport).
            world.state = "FEEDING"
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
    elif bitter_dominant:
        world.state = "AVOIDING"  # bitter rejection (modelled label)
    elif prox_max > 0.52:
        world.state = "AVOIDING"
    elif sensory["odor"] > 0.12:
        world.state = "FORAGING"
    else:
        world.state = "CRUISING"
    return world.state
