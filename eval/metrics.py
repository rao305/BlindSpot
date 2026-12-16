"""Coverage and region area per horizon.

A predictor reports, for each horizon dt after the freeze frame, a region where it
expects the cyclist to be. A region is either a circle (``xy`` and ``radius_m``)
or a polygon (``polygon``: a list of [x, y] vertices). We score two things:

- coverage: whether the true position at t_freeze + dt falls inside the region
- area: the region's size in square meters

The point is to find predictors that draw smaller regions at the same coverage.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from sim.geometry import Json, Point

_T_TOL = 1e-6


@dataclass(frozen=True)
class HorizonScore:
    scene_id: str
    location_group: str
    predictor: str
    dt: float
    covered: bool
    area_m2: float


def polygon_area(poly: list[Point]) -> float:
    """Shoelace area, always positive."""
    n = len(poly)
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2.0


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    """Even-odd rule. Points on an edge count as inside."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        # On the edge: collinear and within the segment's box.
        cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if (
            abs(cross) < 1e-9
            and min(x0, x1) - 1e-9 <= x <= max(x0, x1) + 1e-9
            and min(y0, y1) - 1e-9 <= y <= max(y0, y1) + 1e-9
        ):
            return True
        if (y0 > y) != (y1 > y):
            x_cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < x_cross:
                inside = not inside
    return inside


def region_area(h: Json) -> float:
    if "polygon" in h:
        return polygon_area([(float(a), float(b)) for a, b in h["polygon"]])
    return math.pi * float(h["radius_m"]) ** 2


def region_contains(h: Json, p: Point) -> bool:
    if "polygon" in h:
        return point_in_polygon(p, [(float(a), float(b)) for a, b in h["polygon"]])
    cx, cy = h["xy"]
    return math.hypot(p[0] - cx, p[1] - cy) <= float(h["radius_m"]) + 1e-9


def truth_at(timestamps: list[float], truth_xy: list[list[float]], t: float) -> Point | None:
    for ts, xy in zip(timestamps, truth_xy, strict=True):
        if abs(ts - t) < _T_TOL + 1e-3:
            return (float(xy[0]), float(xy[1]))
    return None


def score_scene(observed: Json, predictions: Json, truth: Json) -> list[HorizonScore]:
    """One score per predictor and horizon. Horizons past the end of the track are skipped."""
    ts = observed["observation"]["timestamps"]
    truth_xy = truth["evaluation"]["truth_xy"]
    rows = []
    for pred in predictions["baselines"]:
        for h in pred["horizons"]:
            p = truth_at(ts, truth_xy, round(pred["t_freeze"] + h["dt"], 3))
            if p is None:
                continue
            rows.append(
                HorizonScore(
                    scene_id=observed["scene_id"],
                    location_group=observed["location_group"],
                    predictor=pred["predictor"],
                    dt=float(h["dt"]),
                    covered=region_contains(h, p),
                    area_m2=region_area(h),
                )
            )
    return rows


def aggregate(rows: list[HorizonScore]) -> list[Json]:
    """Coverage rate and mean area per location group, predictor and horizon."""
    groups: dict[tuple[str, str, float], list[HorizonScore]] = defaultdict(list)
    for r in rows:
        groups[(r.location_group, r.predictor, r.dt)].append(r)
    out = []
    for (loc, pred, dt), rs in sorted(groups.items()):
        out.append(
            {
                "location_group": loc,
                "predictor": pred,
                "dt": dt,
                "n": len(rs),
                "coverage": sum(r.covered for r in rs) / len(rs),
                "mean_area_m2": sum(r.area_m2 for r in rs) / len(rs),
            }
        )
    return out
