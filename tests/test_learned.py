import math

import pytest

from eval.calibrate import sim_examples
from eval.forecast import compare, track_examples, training_pairs, window_example
from models.baselines import constant_velocity
from models.inputs import PredictorInput
from models.learned import LearnedForecaster, fit, frame, ridge, to_local, to_world
from tracks.windows import Track, cut_windows


def _straight(group: str, tid: str, vx: float, vy: float, n: int = 80) -> Track:
    ts = tuple(round(k / 10, 3) for k in range(n))
    xy = tuple((round(1.0 + vx * t, 3), round(2.0 + vy * t, 3)) for t in ts)
    return Track(group, tid, ts, xy)


def test_ridge_recovers_a_linear_map() -> None:
    xs = [[1.0, float(a), float(b)] for a in range(5) for b in range(5)]
    ys = [3.0 + 2.0 * x[1] - 0.5 * x[2] for x in xs]
    w = ridge(xs, ys, lam=0.0)
    assert w == pytest.approx([3.0, 2.0, -0.5], abs=1e-9)


def test_frame_points_along_travel_and_round_trips() -> None:
    ex = window_example(
        _straight("g", "t", 0.0, 3.0), cut_windows(_straight("g", "t", 0.0, 3.0))[0]
    )
    origin, heading = frame(ex.inp)
    assert heading == pytest.approx(math.pi / 2)
    p = (4.0, -1.5)
    assert to_world(to_local(p, origin, heading), origin, heading) == pytest.approx(p)


def test_window_example_stops_at_the_freeze() -> None:
    tr = _straight("g", "t", 2.0, 0.0)
    w = cut_windows(tr)[0]
    ex = window_example(tr, w)
    assert ex.inp.timestamps[-1] == ex.inp.t_freeze == tr.timestamps[w.freeze]
    assert len(ex.inp.visible_xy) == w.freeze - w.start + 1
    assert ex.truth_after(2.0) == tr.xy[w.freeze + 20]


def _straight_model() -> tuple[LearnedForecaster, list[PredictorInput]]:
    tracks = [
        _straight(f"loc{g}", f"t{i}", 1.0 + 0.5 * i, 0.3 * (i - 3))
        for g in range(4)
        for i in range(8)
    ]
    exs = [window_example(t, w) for t in tracks for w in cut_windows(t)]
    return fit(training_pairs(exs)), [e.inp for e in exs]


def test_learns_constant_velocity_on_straight_tracks() -> None:
    model, inputs = _straight_model()
    for inp in inputs[:10]:
        got = {h["dt"]: h["xy"] for h in model(inp)["horizons"]}
        want = {h["dt"]: h["xy"] for h in constant_velocity(inp)["horizons"]}
        for dt in got:
            assert got[dt] == pytest.approx(want[dt], abs=0.05)


def test_model_json_round_trip() -> None:
    model, inputs = _straight_model()
    again = LearnedForecaster.from_json(model.to_json())
    assert again(inputs[0]) == model(inputs[0])


def test_track_examples_hold_out_whole_locations() -> None:
    # Each location starts at its own y, so an example's location shows in its first point.
    tracks = []
    for g in range(4):
        for i in range(3):
            base = _straight(f"loc{g}", f"t{i}", 1.0, 0.0)
            tracks.append(
                Track(
                    base.location_group,
                    base.track_id,
                    base.timestamps,
                    tuple((x, y + 100.0 * g) for x, y in base.xy),
                )
            )
    splits = track_examples(tracks)
    locs = {
        split: {round(e.inp.visible_xy[0][1] / 100.0) for e in exs if e.inp.visible_xy[0]}
        for split, exs in splits.items()
    }
    assert all(splits.values())
    assert len(locs["test"]) == len(locs["calibration"]) == 1
    assert len(locs["train"]) == 2
    assert not (locs["test"] & (locs["train"] | locs["calibration"]))


def test_beats_constant_velocity_on_simulated_scenes() -> None:
    splits = {
        "train": sim_examples(range(2000, 2200)),
        "calibration": sim_examples(range(1000, 1100)),
        "test": sim_examples(range(3000, 3100)),
    }
    model = fit(training_pairs(splits["train"]))
    rows = {
        (n, dt): (cov, area)
        for n, dt, _, cov, area in compare(splits, {"cv": constant_velocity, "learned": model})
    }
    cov_l, area_l = rows[("learned", 2.0)]
    cov_c, area_c = rows[("cv", 2.0)]
    assert abs(cov_l - 0.9) < 0.06 and abs(cov_c - 0.9) < 0.06
    assert area_l < area_c


def test_committed_sim_model_matches_a_fresh_fit() -> None:
    from models.trained import SIM_MODEL_PATH, model_json, train_sim_model

    assert SIM_MODEL_PATH.read_text(encoding="utf-8") == model_json(train_sim_model())
