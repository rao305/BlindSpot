"""Seeded scene generator: one road, one parked van, one fixed observer, one cyclist.

Coordinates are meters. x runs along the road, y across it (positive y is away
from the observer). The clock is a fixed 10 Hz grid; timestamps are k / 10 s.

Determinism: every random draw comes from ``random.Random(seed)`` in a fixed
order that does not depend on the maneuver, so two scenes with the same seed and
different maneuvers share an identical trajectory up to the maneuver onset. The
onset is always later than the moment the van first hides the cyclist.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field

from .geometry import Json, Point, Polygon, Rect, line_of_sight_clear, segment_intersects_convex

CLOCK_HZ = 10
DURATION_S = 10.0
MANEUVERS = ("steady", "slowing", "stopping", "lateral")

# Road cross-section, as (name, y_min, y_max). Drawn by the viewer, not used by physics.
ROAD_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sidewalk", -5.0, -2.2),
    ("parking", -2.2, 0.0),
    ("bike_lane", 0.0, 1.5),
    ("travel_lane", 1.5, 5.0),
    ("travel_lane", 5.0, 8.5),
    ("sidewalk", 8.5, 11.0),
)
ROAD_X = (-6.0, 50.0)
BIKE_LANE_CENTER_Y = 0.75
VAN = Rect(x_min=11.0, y_min=-2.1, x_max=18.0, y_max=-0.1)
OBSERVER: Point = (3.0, -6.0)

START_X = -2.0
# Latest possible first-occlusion time is about 3.54 s (slowest cyclist, 4.0 m/s),
# so maneuvers start at 3.6 s or later and never change the visible prefix.
ONSET_MIN_S = 3.6


@dataclass(frozen=True)
class StaticMap:
    road_x: tuple[float, float] = ROAD_X
    bands: tuple[tuple[str, float, float], ...] = ROAD_BANDS
    blockers: tuple[Rect, ...] = (VAN,)
    observer: Point = OBSERVER
    # Extra drawn areas, such as a side street. Drawn by the viewer, not used by physics.
    areas: tuple[tuple[str, Rect], ...] = ()

    def to_json(self) -> Json:
        out: Json = {
            "road_x": list(self.road_x),
            "bands": [{"name": n, "y_min": lo, "y_max": hi} for n, lo, hi in self.bands],
            "blockers": [dict(kind="van", **b.to_json()) for b in self.blockers],
            "observer": list(self.observer),
            "bike_lane_center_y": BIKE_LANE_CENTER_Y,
        }
        if self.areas:
            out["areas"] = [dict(name=n, **r.to_json()) for n, r in self.areas]
        return out


@dataclass(frozen=True)
class MovingBlocker:
    """Something that blocks the view and moves, such as a turning car."""

    kind: str
    polygons: tuple[Polygon, ...]  # one per frame

    def to_json(self) -> Json:
        return {"kind": self.kind, "polygons": [[list(q) for q in poly] for poly in self.polygons]}


@dataclass
class Scene:
    scene_id: str
    seed: int
    maneuver: str
    static_map: StaticMap
    timestamps: list[float]
    truth_xy: list[Point]
    params: dict[str, float] = field(default_factory=dict)
    moving_blockers: tuple[MovingBlocker, ...] = ()
    location_group: str = "sim_straight_road_v1"


def timestamps(duration_s: float = DURATION_S, hz: int = CLOCK_HZ) -> list[float]:
    n = int(round(duration_s * hz))
    return [round(k / hz, 1) for k in range(n + 1)]


def scene_id(seed: int, maneuver: str) -> str:
    """Stable, shareable id that does not reveal the hidden maneuver."""
    digest = hashlib.sha256(f"blindspot-sim:{seed}:{maneuver}".encode()).hexdigest()
    return f"sim-{digest[:8]}"


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _draw_params(seed: int) -> dict[str, float]:
    """All random draws, in a fixed order, independent of the maneuver."""
    rng = random.Random(seed)
    return {
        "v0": rng.uniform(4.0, 5.0),  # cruising speed, m/s
        "wobble_amp": rng.uniform(0.02, 0.08),  # small lateral sway, m
        "wobble_period": rng.uniform(2.5, 4.0),  # s at cruising speed
        "wobble_phase": rng.uniform(0.0, 2.0 * math.pi),
        "onset": ONSET_MIN_S + rng.uniform(0.0, 0.3),  # s
        "slow_decel": rng.uniform(0.7, 1.0),  # m/s^2
        "slow_target_v": rng.uniform(1.8, 2.4),  # m/s
        "stop_x": rng.uniform(19.5, 21.5),  # m, behind the van
        "lateral_dy": rng.uniform(2.0, 2.8),  # m, toward the travel lane
        "lateral_dur": rng.uniform(1.6, 2.4),  # s
    }


def _distance(t: float, maneuver: str, p: dict[str, float]) -> float:
    """Distance travelled along x since t = 0."""
    v0, onset = p["v0"], p["onset"]
    if t <= onset or maneuver in ("steady", "lateral"):
        return v0 * t
    s_onset = v0 * onset
    tau = t - onset
    if maneuver == "slowing":
        a, v1 = p["slow_decel"], p["slow_target_v"]
        t_brake = (v0 - v1) / a
        if tau <= t_brake:
            return s_onset + v0 * tau - 0.5 * a * tau * tau
        return s_onset + v0 * t_brake - 0.5 * a * t_brake * t_brake + v1 * (tau - t_brake)
    if maneuver == "stopping":
        stop_dist = max(p["stop_x"] - (START_X + s_onset), 0.5)
        a = v0 * v0 / (2.0 * stop_dist)
        t_stop = v0 / a
        tau = min(tau, t_stop)
        return s_onset + v0 * tau - 0.5 * a * tau * tau
    raise ValueError(f"unknown maneuver {maneuver!r}")


def _lateral(t: float, s: float, maneuver: str, p: dict[str, float]) -> float:
    # Sway is tied to distance ridden, so a stopped cyclist holds still.
    wavelength = p["wobble_period"] * p["v0"]
    y = BIKE_LANE_CENTER_Y + p["wobble_amp"] * math.sin(
        2.0 * math.pi * s / wavelength + p["wobble_phase"]
    )
    if maneuver == "lateral" and t > p["onset"]:
        y += p["lateral_dy"] * _smoothstep((t - p["onset"]) / p["lateral_dur"])
    return y


def generate(seed: int, maneuver: str, static_map: StaticMap | None = None) -> Scene:
    if maneuver not in MANEUVERS:
        raise ValueError(f"maneuver must be one of {MANEUVERS}, got {maneuver!r}")
    static_map = static_map or StaticMap()
    p = _draw_params(seed)
    ts = timestamps()
    truth = []
    for t in ts:
        s = _distance(t, maneuver, p)
        truth.append((round(START_X + s, 3), round(_lateral(t, s, maneuver, p), 3)))
    return Scene(
        scene_id=scene_id(seed, maneuver),
        seed=seed,
        maneuver=maneuver,
        static_map=static_map,
        timestamps=ts,
        truth_xy=truth,
        params={k: round(v, 4) for k, v in p.items()},
    )


def visibility_mask(scene: Scene) -> list[bool]:
    """Per-frame line of sight from the fixed observer to the cyclist."""
    obs = scene.static_map.observer
    blockers = list(scene.static_map.blockers)
    return [
        line_of_sight_clear(obs, xy, blockers)
        and not any(
            segment_intersects_convex(obs, xy, m.polygons[k]) for m in scene.moving_blockers
        )
        for k, xy in enumerate(scene.truth_xy)
    ]
