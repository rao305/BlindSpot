"""Reference predictors: constant velocity and hold-last-position."""

from __future__ import annotations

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


BASELINES = (constant_velocity, hold_last)
