"""2D geometry helpers for line-of-sight occlusion. All units are meters."""

from __future__ import annotations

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
