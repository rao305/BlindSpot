"""Demo scene: a car turning right across the bike lane hides the cyclist.

The camera sits in an oncoming car waiting in the far travel lane, past the side
street. A faster car in the near travel lane overtakes the cyclist, slows and turns
right into the side street, across the bike lane. Once it is level with the cyclist it
blocks the camera's view. Hidden behind it, the cyclist brakes to let it through, then
rides on. A straight-line
guess sends the cyclist through the turning car; the truth is a stop.

Same conventions as `sim.scene`: meters, x along the road, 10 Hz clock, every random
draw from `random.Random(seed)` in a fixed order.
"""

from __future__ import annotations

import hashlib
import math
import random

from .geometry import Point, Polygon, Rect, oriented_box
from .scene import BIKE_LANE_CENTER_Y, ROAD_BANDS, MovingBlocker, Scene, StaticMap, timestamps

MANEUVER = "yield_to_turning_car"
LOCATION_GROUP = "sim_turning_car_v1"

CAMERA: Point = (36.0, 7.0)
SIDE_STREET = Rect(x_min=24.0, y_min=-12.0, x_max=31.0, y_max=0.0)
CAR_LENGTH_M, CAR_WIDTH_M = 4.6, 1.9
CAR_LANE_Y = 3.25
TURN_RADIUS_M = 5.0
TURN_START_X = SIDE_STREET.x_min + (SIDE_STREET.x_max - SIDE_STREET.x_min) / 2 - TURN_RADIUS_M
TURN_CENTER: Point = (TURN_START_X, CAR_LANE_Y - TURN_RADIUS_M)
CYCLIST_START_X = -2.0
# The car's route is measured from here.
ROUTE_START_X = -20.0
# The cyclist waits behind this x while the car is across the bike lane.
YIELD_X = TURN_START_X - 0.5


def static_map() -> StaticMap:
    return StaticMap(
        blockers=(),
        observer=CAMERA,
        areas=(("side_street", SIDE_STREET),),
    )


def scene_id(seed: int) -> str:
    digest = hashlib.sha256(f"blindspot-sim:{seed}:{MANEUVER}".encode()).hexdigest()
    return f"sim-{digest[:8]}"


def _draw_params(seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    return {
        "v_bike": rng.uniform(4.2, 4.8),  # m/s
        "bike_decel": rng.uniform(1.8, 2.4),  # m/s^2
        "bike_accel": rng.uniform(0.9, 1.3),  # m/s^2
        "car_start_x": rng.uniform(-13.0, -11.0),  # car center at t = 0, behind the cyclist
        "car_v": rng.uniform(7.0, 8.0),  # m/s before the turn
        "car_turn_v": rng.uniform(4.0, 4.6),  # m/s through the turn
        "car_exit_accel": rng.uniform(1.5, 2.0),  # m/s^2 after the turn
    }


def _car_pose(s: float) -> tuple[Point, float]:
    """Center and heading of the car after `s` meters along its route."""
    straight = TURN_START_X - ROUTE_START_X
    arc = TURN_RADIUS_M * math.pi / 2
    x0 = ROUTE_START_X
    if s <= straight:
        return (x0 + s, CAR_LANE_Y), 0.0
    if s <= straight + arc:
        a = (s - straight) / TURN_RADIUS_M  # radians turned
        cx, cy = TURN_CENTER
        return (cx + TURN_RADIUS_M * math.sin(a), cy + TURN_RADIUS_M * math.cos(a)), -a
    rest = s - straight - arc
    return (TURN_CENTER[0] + TURN_RADIUS_M, TURN_CENTER[1] - rest), -math.pi / 2


def _car_distances(ts: list[float], p: dict[str, float]) -> list[float]:
    """Distance along the route per frame: cruise beside the cyclist, slow into the
    turn, hold turn speed through it, then speed up out of it."""
    straight = TURN_START_X - ROUTE_START_X
    arc = TURN_RADIUS_M * math.pi / 2
    v_cruise, v_turn = p["car_v"], p["car_turn_v"]
    brake_from = straight - 8.0  # start slowing 8 m before the turn
    a_brake = (v_cruise**2 - v_turn**2) / (2 * 8.0)
    dt = ts[1] - ts[0]
    s, v, out = p["car_start_x"] - ROUTE_START_X, v_cruise, []
    for _ in ts:
        out.append(s)
        if s < brake_from:
            v = v_cruise
        elif s < straight:
            v = max(v_turn, v - a_brake * dt)
        elif s < straight + arc:
            v = v_turn
        else:
            v = min(v_cruise, v + p["car_exit_accel"] * dt)
        s += v * dt
    return out


def _bike_lane_clear(poly: Polygon) -> bool:
    """True when the car is clear of the bike lane ahead of the waiting cyclist."""
    lo = next(b for b in ROAD_BANDS if b[0] == "bike_lane")
    ys = [q[1] for q in poly]
    xs = [q[0] for q in poly]
    return max(ys) < lo[1] - 0.3 or max(xs) < YIELD_X


def generate_turning(seed: int) -> Scene:
    p = _draw_params(seed)
    ts = timestamps()
    car = tuple(
        oriented_box(*_car_pose(s), CAR_LENGTH_M, CAR_WIDTH_M) for s in _car_distances(ts, p)
    )
    # Cyclist: ride, brake to stop at YIELD_X once the car starts its turn, wait until it
    # has cleared the bike lane, then ride on.
    dt = ts[1] - ts[0]
    x, v = CYCLIST_START_X, p["v_bike"]
    turning = False
    xs = []
    for k in range(len(ts)):
        xs.append(round(x, 3))
        car_x = sum(q[0] for q in car[k]) / 4
        turning = turning or car_x >= TURN_START_X - 4.0
        blocked = turning and not _bike_lane_clear(car[k])
        if blocked:
            gap = max(YIELD_X - x, 0.0)
            need = v * v / (2 * gap) if gap > 1e-6 else math.inf
            v = max(0.0, v - max(p["bike_decel"], need) * dt) if need > 0.3 else v
            if gap <= 1e-6:
                v = 0.0
        else:
            v = min(p["v_bike"], v + p["bike_accel"] * dt)
        x = min(x + v * dt, YIELD_X) if blocked else x + v * dt
    truth = [(x, BIKE_LANE_CENTER_Y) for x in xs]
    return Scene(
        scene_id=scene_id(seed),
        seed=seed,
        maneuver=MANEUVER,
        static_map=static_map(),
        timestamps=ts,
        truth_xy=truth,
        params={k: round(val, 4) for k, val in p.items()},
        moving_blockers=(MovingBlocker("car", car),),
        location_group=LOCATION_GROUP,
    )
