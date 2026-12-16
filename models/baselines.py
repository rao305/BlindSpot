"""Reference predictors: constant velocity, hold-last-position and lane-aware."""

from __future__ import annotations

import math

from sim.geometry import Json

from .inputs import PredictorInput

HORIZONS_S = (0.5, 1.0, 2.0)
HISTORY_S = 1.0
PATH_SPAN_S = 4.0
PATH_STEP_S = 0.1
# Placeholder radii that grow with horizon. Not calibrated: calibration comes
# later, against real tracks held out by location.
RADIUS_BASE_M = 0.3
RADIUS_PER_S_M = 0.6


def _fit_velocity(ts: list[float], xs: list[float]) -> float:
    """Least-squares slope of xs over ts."""
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    mx = sum(xs) / n
    num = sum((t - mt) * (x - mx) for t, x in zip(ts, xs, strict=True))
    den = sum((t - mt) ** 2 for t in ts)
    return num / den if den > 0 else 0.0


def constant_velocity(inp: PredictorInput) -> Json:
    """Extrapolate from the last sighting with velocity fit over the last 1 s seen."""
    t_f = inp.t_freeze
    hist = [
        (t, p)
        for t, p, m in zip(inp.timestamps, inp.visible_xy, inp.mask, strict=True)
        if m and p is not None and t >= t_f - HISTORY_S - 1e-9
    ]
    ts = [t for t, _ in hist]
    vx = _fit_velocity(ts, [p[0] for _, p in hist])
    vy = _fit_velocity(ts, [p[1] for _, p in hist])
    last = inp.visible_xy[inp.freeze_index]
    if last is None:
        raise ValueError("freeze frame must be visible")
    x0, y0 = last

    def at(dt: float) -> list[float]:
        return [round(x0 + vx * dt, 3), round(y0 + vy * dt, 3)]

    steps = int(round(PATH_SPAN_S / PATH_STEP_S))
    path = [[round(t_f + k * PATH_STEP_S, 1), *at(k * PATH_STEP_S)] for k in range(steps + 1)]
    return {
        "predictor": "constant_velocity",
        "freeze_index": inp.freeze_index,
        "t_freeze": t_f,
        "history_s": HISTORY_S,
        "velocity_xy": [round(vx, 4), round(vy, 4)],
        "path": path,
        "horizons": [
            {
                "dt": h,
                "xy": at(h),
                "radius_m": round(RADIUS_BASE_M + RADIUS_PER_S_M * h, 3),
                "calibrated": False,
            }
            for h in HORIZONS_S
        ],
    }


def hold_last(inp: PredictorInput) -> Json:
    """Assume the cyclist stays where they were last seen.

    A cheap sanity check: it should win on stops and lose everywhere else. Regions
    use the same placeholder radii as constant velocity so areas are comparable.
    """
    last = inp.visible_xy[inp.freeze_index]
    if last is None:
        raise ValueError("freeze frame must be visible")
    xy = [round(last[0], 3), round(last[1], 3)]
    t_f = inp.t_freeze
    steps = int(round(PATH_SPAN_S / PATH_STEP_S))
    return {
        "predictor": "hold_last",
        "freeze_index": inp.freeze_index,
        "t_freeze": t_f,
        "history_s": 0.0,
        "velocity_xy": [0.0, 0.0],
        "path": [[round(t_f + k * PATH_STEP_S, 1), *xy] for k in range(steps + 1)],
        "horizons": [
            {
                "dt": h,
                "xy": list(xy),
                "radius_m": round(RADIUS_BASE_M + RADIUS_PER_S_M * h, 3),
                "calibrated": False,
            }
            for h in HORIZONS_S
        ],
    }


# Lane-aware: how fast the cyclist drifts back to the lane center (seconds).
LANE_RELAX_S = 1.0
ELLIPSE_VERTICES = 24


def _bike_lane(static_map: Json) -> tuple[float, float, float]:
    """(y_min, y_max, center_y) of the bike lane. The road runs along +x."""
    for band in static_map.get("bands", []):
        if band["name"] == "bike_lane":
            lo, hi = float(band["y_min"]), float(band["y_max"])
            center = float(static_map.get("bike_lane_center_y", (lo + hi) / 2))
            return lo, hi, center
    raise ValueError("static map has no bike lane")


def _ellipse(cx: float, cy: float, ax: float, ay: float) -> list[list[float]]:
    return [
        [
            round(cx + ax * math.cos(2 * math.pi * k / ELLIPSE_VERTICES), 3),
            round(cy + ay * math.sin(2 * math.pi * k / ELLIPSE_VERTICES), 3),
        ]
        for k in range(ELLIPSE_VERTICES)
    ]


def lane_aware(inp: PredictorInput) -> Json:
    """Follow the bike lane instead of a straight line.

    Speed along the lane comes from the same 1 s fit as constant velocity (never
    backwards). The cross-lane offset relaxes toward the lane center. Each region
    is an ellipse: as long along the lane as the constant-velocity circle, but no
    wider than half the lane on each side, so it hugs the lane instead of spilling
    into traffic and parking.
    """
    cv = constant_velocity(inp)
    lo, hi, center = _bike_lane(inp.static_local_map)
    half_width = (hi - lo) / 2
    last = inp.visible_xy[inp.freeze_index]
    if last is None:
        raise ValueError("freeze frame must be visible")
    x0, y0 = last
    v_along = max(float(cv["velocity_xy"][0]), 0.0)
    t_f = inp.t_freeze

    def at(dt: float) -> list[float]:
        y = center + (y0 - center) * math.exp(-dt / LANE_RELAX_S)
        return [round(x0 + v_along * dt, 3), round(y, 3)]

    steps = int(round(PATH_SPAN_S / PATH_STEP_S))
    horizons = []
    for h in HORIZONS_S:
        r = round(RADIUS_BASE_M + RADIUS_PER_S_M * h, 3)
        xy = at(h)
        horizons.append(
            {
                "dt": h,
                "xy": xy,
                "radius_m": r,
                "polygon": _ellipse(xy[0], xy[1], r, min(r, half_width)),
                "calibrated": False,
            }
        )
    return {
        "predictor": "lane_aware",
        "freeze_index": inp.freeze_index,
        "t_freeze": t_f,
        "history_s": HISTORY_S,
        "velocity_xy": [round(v_along, 4), 0.0],
        "path": [[round(t_f + k * PATH_STEP_S, 1), *at(k * PATH_STEP_S)] for k in range(steps + 1)],
        "horizons": horizons,
    }


BASELINES = (constant_velocity, hold_last, lane_aware)
