"""A small learned forecaster: ridge regression in the cyclist's own frame.

The observed history is turned into the cyclist's frame: origin at the last sighting,
x along the direction of travel. Features are where the cyclist was 0.5, 1, 1.5 and
2 s before the freeze, in that frame. Targets are where they are 0.5, 1 and 2 s
after it. A ridge regression maps one to the other, so the model can learn braking,
drift and turning that constant velocity cannot.

Each region is an ellipse in the same frame, with axes from the spread of the
training residuals along and across the direction of travel. Calibration then
scales it like any other predictor's region.

Pure Python: the system is 9 by 9, so no linear algebra library is needed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sim.geometry import Json, Point

from .baselines import ELLIPSE_VERTICES, HORIZONS_S, PATH_SPAN_S, PATH_STEP_S
from .inputs import PredictorInput

LAGS_S = (0.5, 1.0, 1.5, 2.0)
HEADING_FIT_S = 1.0
MIN_SPEED_MPS = 0.2
RIDGE = 1e-2
MIN_AXIS_M = 0.05


def _history(inp: PredictorInput) -> list[tuple[float, Point]]:
    return [
        (t, p)
        for t, p, m in zip(inp.timestamps, inp.visible_xy, inp.mask, strict=True)
        if m and p is not None
    ]


def _position_at(hist: list[tuple[float, Point]], t: float) -> Point:
    """Interpolated position at t; before the first sighting, extrapolate backwards."""
    if t <= hist[0][0]:
        if len(hist) == 1:
            return hist[0][1]
        (t0, p0), (t1, p1) = hist[0], hist[min(len(hist) - 1, 5)]
        u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)
    for (ta, pa), (tb, pb) in zip(hist, hist[1:], strict=False):
        if ta <= t <= tb:
            u = (t - ta) / (tb - ta) if tb > ta else 0.0
            return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)
    return hist[-1][1]


def frame(inp: PredictorInput) -> tuple[Point, float]:
    """Origin and heading of the cyclist's frame at the freeze."""
    hist = _history(inp)
    if not hist:
        raise ValueError("no visible history")
    t_f, last = hist[-1]
    for span in (HEADING_FIT_S, max(LAGS_S)):
        back = _position_at(hist, t_f - span)
        dx, dy = last[0] - back[0], last[1] - back[1]
        if math.hypot(dx, dy) >= MIN_SPEED_MPS * span:
            return last, math.atan2(dy, dx)
    return last, 0.0


def to_local(p: Point, origin: Point, heading: float) -> Point:
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = p[0] - origin[0], p[1] - origin[1]
    return (c * dx + s * dy, -s * dx + c * dy)


def to_world(q: Point, origin: Point, heading: float) -> Point:
    c, s = math.cos(heading), math.sin(heading)
    return (origin[0] + c * q[0] - s * q[1], origin[1] + s * q[0] + c * q[1])


def features(inp: PredictorInput) -> list[float]:
    hist = _history(inp)
    origin, heading = frame(inp)
    t_f = hist[-1][0]
    out = [1.0]
    for lag in LAGS_S:
        out.extend(to_local(_position_at(hist, t_f - lag), origin, heading))
    return out


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular system")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def ridge(xs: Sequence[Sequence[float]], ys: Sequence[float], lam: float = RIDGE) -> list[float]:
    """Ridge weights; the first feature is the intercept and is not penalized."""
    d = len(xs[0])
    a = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, y in zip(xs, ys, strict=True):
        for i in range(d):
            b[i] += x[i] * y
            for j in range(d):
                a[i][j] += x[i] * x[j]
    for i in range(1, d):
        a[i][i] += lam * len(xs)
    return _solve(a, b)


@dataclass(frozen=True)
class LearnedForecaster:
    # horizon dt -> (weights for local x, weights for local y)
    weights: dict[float, tuple[tuple[float, ...], tuple[float, ...]]]
    # horizon dt -> (spread along travel, spread across travel), meters
    spread: dict[float, tuple[float, float]]

    def mean_local(self, feats: list[float], dt: float) -> Point:
        wx, wy = self.weights[dt]
        return (
            sum(w * f for w, f in zip(wx, feats, strict=True)),
            sum(w * f for w, f in zip(wy, feats, strict=True)),
        )

    def __call__(self, inp: PredictorInput) -> Json:
        feats = features(inp)
        origin, heading = frame(inp)
        local = {0.0: (0.0, 0.0)} | {dt: self.mean_local(feats, dt) for dt in HORIZONS_S}

        def at(dt: float) -> Point:
            knots = sorted(local)
            if dt >= knots[-1]:
                a, b = knots[-2], knots[-1]
                (xa, ya), (xb, yb) = local[a], local[b]
                u = (dt - b) / (b - a)
                q = (xb + (xb - xa) * u, yb + (yb - ya) * u)
            else:
                b = next(k for k in knots if k >= dt)
                a = max(k for k in knots if k <= dt)
                (xa, ya), (xb, yb) = local[a], local[b]
                u = (dt - a) / (b - a) if b > a else 0.0
                q = (xa + (xb - xa) * u, ya + (yb - ya) * u)
            return to_world(q, origin, heading)

        horizons = []
        for dt in HORIZONS_S:
            cx, cy = local[dt]
            ax, ay = self.spread[dt]
            poly = [
                to_world(
                    (
                        cx + ax * math.cos(2 * math.pi * k / ELLIPSE_VERTICES),
                        cy + ay * math.sin(2 * math.pi * k / ELLIPSE_VERTICES),
                    ),
                    origin,
                    heading,
                )
                for k in range(ELLIPSE_VERTICES)
            ]
            xy = to_world((cx, cy), origin, heading)
            horizons.append(
                {
                    "dt": dt,
                    "xy": [round(xy[0], 3), round(xy[1], 3)],
                    "radius_m": round(max(ax, ay), 3),
                    "polygon": [[round(x, 3), round(y, 3)] for x, y in poly],
                    "calibrated": False,
                }
            )
        t_f = inp.t_freeze
        steps = int(round(PATH_SPAN_S / PATH_STEP_S))
        path = []
        for k in range(steps + 1):
            x, y = at(k * PATH_STEP_S)
            path.append([round(t_f + k * PATH_STEP_S, 1), round(x, 3), round(y, 3)])
        return {
            "predictor": "learned",
            "freeze_index": inp.freeze_index,
            "t_freeze": t_f,
            "history_s": max(LAGS_S),
            "path": path,
            "horizons": horizons,
        }

    def to_json(self) -> Json:
        return {
            "lags_s": list(LAGS_S),
            "horizons": [
                {
                    "dt": dt,
                    "weights_x": list(self.weights[dt][0]),
                    "weights_y": list(self.weights[dt][1]),
                    "spread": list(self.spread[dt]),
                }
                for dt in sorted(self.weights)
            ],
        }

    @classmethod
    def from_json(cls, data: Json) -> LearnedForecaster:
        if tuple(data["lags_s"]) != LAGS_S:
            raise ValueError("model was trained with other lags")
        weights = {}
        spread = {}
        for h in data["horizons"]:
            dt = float(h["dt"])
            weights[dt] = (tuple(h["weights_x"]), tuple(h["weights_y"]))
            ax, ay = h["spread"]
            spread[dt] = (float(ax), float(ay))
        return cls(weights, spread)


def fit(samples: Iterable[tuple[PredictorInput, dict[float, Point]]]) -> LearnedForecaster:
    """Train on (input, truth after dt) pairs. Truth is in world coordinates."""
    rows: dict[float, list[tuple[list[float], Point]]] = {dt: [] for dt in HORIZONS_S}
    for inp, truth in samples:
        feats = features(inp)
        origin, heading = frame(inp)
        for dt in HORIZONS_S:
            if dt in truth:
                rows[dt].append((feats, to_local(truth[dt], origin, heading)))
    weights = {}
    spread = {}
    for dt, data in rows.items():
        if len(data) < len(LAGS_S) * 2 + 2:
            raise ValueError(f"too few training examples at {dt} s: {len(data)}")
        xs = [f for f, _ in data]
        wx = ridge(xs, [q[0] for _, q in data])
        wy = ridge(xs, [q[1] for _, q in data])
        weights[dt] = (tuple(wx), tuple(wy))
        model = LearnedForecaster({dt: weights[dt]}, {dt: (1.0, 1.0)})
        res = [(q[0] - m[0], q[1] - m[1]) for f, q in data for m in [model.mean_local(f, dt)]]
        sx = math.sqrt(sum(r[0] ** 2 for r in res) / len(res))
        sy = math.sqrt(sum(r[1] ** 2 for r in res) / len(res))
        spread[dt] = (max(sx, MIN_AXIS_M), max(sy, MIN_AXIS_M))
    return LearnedForecaster(weights, spread)
