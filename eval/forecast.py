"""Train the learned forecaster and compare it with the baselines.

Train on one set of examples, calibrate every predictor to the same coverage on a
second, and report coverage and mean region area on a third. With equal coverage,
the smaller region wins.

Simulated scenes use separate seed ranges for the three sets. Real tracks are split
by location, so the test set is a place none of the predictors were fitted or
calibrated on (ADR 0003).

Usage:
  python -m eval.forecast --source sim
  python -m eval.forecast --source av2 --root /path/to/av2/motion-forecasting/val
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from eval.calibrate import Example, Predictor, calibrate, evaluate, sim_examples
from models.baselines import HORIZONS_S, constant_velocity, hold_last, lane_aware
from models.inputs import PredictorInput
from models.learned import LearnedForecaster, fit
from sim.geometry import Point
from tracks.splits import assign_locations, split_windows
from tracks.windows import Track, Window

SIM_SEEDS = {
    "train": range(2000, 2400),
    "calibration": range(1000, 1200),
    "test": range(3000, 3200),
}


def window_example(track: Track, w: Window) -> Example:
    """The window's history as a fully visible observed prefix, its future as truth."""
    ts = track.timestamps[w.start : w.end + 1]
    xy = track.xy[w.start : w.end + 1]
    k = w.freeze - w.start
    inp = PredictorInput(
        freeze_index=k,
        t_freeze=ts[k],
        timestamps=ts[: k + 1],
        visible_xy=xy[: k + 1],
        mask=(True,) * (k + 1),
        static_local_map={},
    )
    return Example(inp, ts, xy)


def track_examples(tracks: Iterable[Track], seed: int = 0) -> dict[str, list[Example]]:
    """Examples per split, with whole locations held out."""
    tracks = list(tracks)
    assignment = assign_locations({t.location_group for t in tracks}, seed=seed)
    by_id = {(t.location_group, t.track_id): t for t in tracks}
    windows = split_windows(tracks, assignment)
    return {
        split: [window_example(by_id[(w.location_group, w.track_id)], w) for w in ws]
        for split, ws in windows.items()
    }


def training_pairs(examples: Iterable[Example]) -> list[tuple[PredictorInput, dict[float, Point]]]:
    out = []
    for ex in examples:
        truth = {dt: p for dt in HORIZONS_S if (p := ex.truth_after(dt)) is not None}
        if truth:
            out.append((ex.inp, truth))
    return out


def compare(
    splits: Mapping[str, list[Example]],
    predictors: Mapping[str, Predictor],
    coverage: float = 0.9,
) -> list[tuple[str, float, int, float, float]]:
    """Rows of (predictor, dt, n, coverage, mean area m^2) on the test split."""
    rows = []
    for name, pred in predictors.items():
        scales = calibrate(pred, splits["calibration"], coverage)
        for dt, (n, cov, area) in evaluate(pred, scales, splits["test"], coverage).items():
            rows.append((name, dt, n, cov, area))
    return rows


def format_rows(rows: Iterable[tuple[str, float, int, float, float]]) -> str:
    lines = [f"{'predictor':<18}{'dt':>5}{'n':>7}{'coverage':>10}{'area m2':>10}"]
    for name, dt, n, cov, area in rows:
        lines.append(f"{name:<18}{dt:>5.1f}{n:>7}{cov:>10.2f}{area:>10.1f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the learned forecaster and compare.")
    ap.add_argument("--source", choices=("sim", "av2"), default="sim")
    ap.add_argument("--root", type=Path, help="Argoverse 2 split folder (with --source av2)")
    ap.add_argument("--limit", type=int, default=None, help="read at most this many scenarios")
    ap.add_argument("--coverage", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, help="write the trained model as JSON")
    args = ap.parse_args()
    predictors: dict[str, Predictor] = {
        "constant_velocity": constant_velocity,
        "hold_last": hold_last,
    }
    if args.source == "sim":
        splits = {split: sim_examples(seeds) for split, seeds in SIM_SEEDS.items()}
        predictors["lane_aware"] = lane_aware
    else:
        if args.root is None:
            ap.error("--root is required with --source av2")
        from tracks.av2 import iter_tracks

        splits = track_examples(iter_tracks(args.root, args.limit), args.seed)
    print({k: len(v) for k, v in splits.items()})
    model: LearnedForecaster = fit(training_pairs(splits["train"]))
    predictors["learned"] = model
    print(format_rows(compare(splits, predictors, args.coverage)))
    if args.save:
        args.save.write_text(json.dumps(model.to_json(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
