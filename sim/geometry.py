"""2D geometry helpers for line-of-sight occlusion. All units are meters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

Point = tuple[float, float]
Json = dict[str, Any]


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle, used for the stationary blocker (the van)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def to_json(self) -> Json:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
        }


def segment_intersects_rect(a: Point, b: Point, rect: Rect) -> bool:
    """True if the closed segment a->b touches the rectangle.

    Liang-Barsky clipping: shrink the parameter interval [0, 1] against each
    slab of the rectangle; the segment hits the rectangle if it stays non-empty.
    """
    x0, y0 = a
    dx = b[0] - x0
    dy = b[1] - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - rect.x_min),
        (dx, rect.x_max - x0),
        (-dy, y0 - rect.y_min),
        (dy, rect.y_max - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return False  # parallel to this slab and outside it
            continue
        t = q / p
        if p < 0.0:
            if t > t1:
                return False
            t0 = max(t0, t)
        else:
            if t < t0:
                return False
            t1 = min(t1, t)
    return t0 <= t1


def line_of_sight_clear(observer: Point, target: Point, blockers: list[Rect]) -> bool:
    """True if no blocker sits on the straight line from observer to target."""
    return not any(segment_intersects_rect(observer, target, r) for r in blockers)


Polygon = tuple[Point, ...]


def oriented_box(center: Point, heading: float, length: float, width: float) -> Polygon:
    """Corners of a length x width box centered at `center`, long side along `heading`
    (radians, 0 = +x). Counter-clockwise, rounded to millimeters."""
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = length / 2.0, width / 2.0
    corners = ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))
    return tuple(
        (round(center[0] + u * c - v * s, 3), round(center[1] + u * s + v * c, 3))
        for u, v in corners
    )


def segment_intersects_convex(a: Point, b: Point, poly: Polygon) -> bool:
    """True if the closed segment a->b touches the convex polygon (any winding).

    Cyrus-Beck clipping, the polygon version of the Liang-Barsky test above.
    """
    n = len(poly)
    if n < 3:
        raise ValueError("polygon needs at least 3 corners")
    # Orientation: +1 for counter-clockwise.
    area2 = sum(
        poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)
    )
    sign = 1.0 if area2 > 0 else -1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for i in range(n):
        p0, p1 = poly[i], poly[(i + 1) % n]
        # Inward normal of edge p0->p1.
        nx, ny = -(p1[1] - p0[1]) * sign, (p1[0] - p0[0]) * sign
        num = nx * (a[0] - p0[0]) + ny * (a[1] - p0[1])  # >= 0 means a is inside this edge
        den = nx * dx + ny * dy
        if den == 0.0:
            if num < 0.0:
                return False
            continue
        t = -num / den
        if den > 0.0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True
