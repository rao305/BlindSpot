"""Size prediction regions so they cover the truth a chosen fraction of the time.

Split conformal prediction, one scale per horizon. For each calibration example we
find the smallest factor by which the predictor's own region (circle or polygon,
scaled about its center) would have to grow or shrink to contain the true position.
The calibrated scale is the ceil((n + 1) * coverage)-th smallest of those factors.
On fresh examples drawn the same way, scaled regions then cover the truth at least
`coverage` of the time on average. The guarantee holds only when the calibration and
test examples are exchangeable, which is why real data is calibrated on its own
held-out location (ADR 0003). Simulated scenes that share a seed share a ride up to
the maneuver, so coverage on any one test draw scatters a few points around the
target; averaged over draws it sits on it.

Usage: python -m eval.calibrate --coverage 0.9
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from eval.metrics import point_in_polygon, region_area, region_contains
from models.baselines import BASELINES
from models.inputs import PredictorInput, build_input
from sim.export import observed_bundle
from sim.geometry import Json, Point
from sim.scene import MANEUVERS, Scene, generate, visibility_mask
from sim.turning import generate_turning

Predictor = Callable[[PredictorInput], Json]
_MAX_SCALE = 1e3


@dataclass(frozen=True)
class Example:
    inp: PredictorInput
    timestamps: tuple[float, ...]
    truth_xy: tuple[Point, ...]

    def truth_after(self, dt: float) -> Point | None:
        t = self.inp.t_freeze + dt
        for ts, p in zip(self.timestamps, self.truth_xy, strict=True):
            if abs(ts - t) < 1e-6:
                return p
        return None


def _scaled(h: Json, s: float) -> Json:
    cx, cy = h["xy"]
    out = dict(h)
    out["radius_m"] = round(h["radius_m"] * s, 3)
    if "polygon" in h:
        out["polygon"] = [
            [round(cx + (x - cx) * s, 3), round(cy + (y - cy) * s, 3)] for x, y in h["polygon"]
        ]
    return out


def nonconformity(h: Json, truth: Point) -> float:
    """Smallest scale of the region about its center that still contains `truth`."""
    if "polygon" not in h:
        r = float(h["radius_m"])
        return math.dist(h["xy"], truth) / r if r > 0 else math.inf
    cx, cy = h["xy"]

    def inside(s: float) -> bool:
        poly = [(cx + (x - cx) * s, cy + (y - cy) * s) for x, y in h["polygon"]]
        return point_in_polygon(truth, poly)

    hi = 1.0
    while not inside(hi):
        hi *= 2.0
        if hi > _MAX_SCALE:
            return math.inf
    lo = 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if inside(mid):
            hi = mid
        else:
            lo = mid
    return hi


def conformal_scale(scores: Iterable[float], coverage: float) -> float:
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between 0 and 1")
    ranked = sorted(scores)
    n = len(ranked)
    k = math.ceil((n + 1) * coverage)
    if k > n:
        raise ValueError(f"{n} calibration examples are too few for coverage {coverage}")
    return ranked[k - 1]


def calibrate(
    predictor: Predictor, examples: Iterable[Example], coverage: float
) -> dict[float, float]:
    """Scale per horizon dt."""
    scores: dict[float, list[float]] = {}
    for ex in examples:
        for h in predictor(ex.inp)["horizons"]:
            truth = ex.truth_after(h["dt"])
            if truth is not None:
                scores.setdefault(h["dt"], []).append(nonconformity(h, truth))
    return {dt: conformal_scale(s, coverage) for dt, s in sorted(scores.items())}


def apply(prediction: Json, scales: dict[float, float], coverage: float) -> Json:
    """The prediction with every region scaled and marked as calibrated."""
    out = dict(prediction)
    out["horizons"] = [
        {**_scaled(h, scales[h["dt"]]), "calibrated": True, "coverage_target": coverage}
        for h in prediction["horizons"]
    ]
    return out


def evaluate(
    predictor: Predictor, scales: dict[float, float], examples: Iterable[Example], coverage: float
) -> dict[float, tuple[int, float, float]]:
    """dt -> (n, coverage, mean area in m^2) of the scaled regions."""
    hits: dict[float, list[tuple[bool, float]]] = {}
    for ex in examples:
        for h in apply(predictor(ex.inp), scales, coverage)["horizons"]:
            truth = ex.truth_after(h["dt"])
            if truth is not None:
                hits.setdefault(h["dt"], []).append((region_contains(h, truth), region_area(h)))
    return {
        dt: (len(v), sum(c for c, _ in v) / len(v), sum(a for _, a in v) / len(v))
        for dt, v in sorted(hits.items())
    }


def example_from_scene(scene: Scene) -> Example | None:
    inp = build_input(observed_bundle(scene, visibility_mask(scene)))
    if inp is None:
        return None
    return Example(inp, tuple(scene.timestamps), tuple(scene.truth_xy))


def sim_examples(seeds: Iterable[int]) -> list[Example]:
    """Every van maneuver plus the turning car, for each seed."""
    out = []
    for seed in seeds:
        for scene in [*(generate(seed, m) for m in MANEUVERS), generate_turning(seed)]:
            ex = example_from_scene(scene)
            if ex is not None:
                out.append(ex)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate baseline regions on simulated scenes.")
    ap.add_argument("--coverage", type=float, default=0.9)
    ap.add_argument("--n-seeds", type=int, default=200, help="seeds per split")
    args = ap.parse_args()
    cal = sim_examples(range(1000, 1000 + args.n_seeds))
    test = sim_examples(range(2000, 2000 + args.n_seeds))
    print(f"calibration {len(cal)} scenes, test {len(test)} scenes, target {args.coverage:.2f}")
    print(f"{'predictor':<20}{'dt':>5}{'scale':>8}{'coverage':>10}{'mean_area_m2':>14}")
    for f in BASELINES:
        scales = calibrate(f, cal, args.coverage)
        for dt, (_, cov, area) in evaluate(f, scales, test, args.coverage).items():
            print(f"{f.__name__:<20}{dt:>5}{scales[dt]:>8.2f}{cov:>10.2f}{area:>14.2f}")


if __name__ == "__main__":
    main()
