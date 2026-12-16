"""Predictor input and constant-velocity baseline."""

from __future__ import annotations

import pytest

from models.baselines import HORIZONS_S, constant_velocity, hold_last, lane_aware
from models.inputs import build_input, freeze_index
from sim.geometry import Json
from sim.scene import MANEUVERS, generate, visibility_mask


def observed_from_sim(seed: int, maneuver: str) -> Json:
    """Observed-only bundle shape built straight from the simulator."""
    scene = generate(seed, maneuver)
    mask = visibility_mask(scene)
    return {
        "static_local_map": scene.static_map.to_json(),
        "observation": {
            "timestamps": scene.timestamps,
            "visible_xy_or_null": [
                list(p) if m else None for p, m in zip(scene.truth_xy, mask, strict=True)
            ],
            "mask": mask,
        },
    }


def test_freeze_index_is_last_visible_before_first_hidden() -> None:
    assert freeze_index([False, True, True, False, True]) == 2
    assert freeze_index([True, True, True]) is None
    assert freeze_index([False, False]) is None


def test_input_stops_at_freeze_frame() -> None:
    obs = observed_from_sim(7, "steady")
    inp = build_input(obs)
    assert inp is not None
    assert len(inp.timestamps) == inp.freeze_index + 1
    assert all(inp.mask)
    assert inp.visible_xy[-1] is not None
    assert inp.t_freeze == inp.timestamps[-1]
    assert not obs["observation"]["mask"][inp.freeze_index + 1]


def test_input_has_no_metadata() -> None:
    inp = build_input(observed_from_sim(7, "steady"))
    assert inp is not None
    assert set(inp.to_json()) == {
        "freeze_index",
        "t_freeze",
        "timestamps",
        "visible_xy_or_null",
        "mask",
        "static_local_map",
    }


@pytest.mark.parametrize("key", ["evaluation", "truth_xy"])
def test_refuses_bundle_with_truth(key: str) -> None:
    obs = observed_from_sim(7, "steady")
    obs[key] = []
    with pytest.raises(ValueError):
        build_input(obs)


def test_never_hidden_gives_no_input() -> None:
    obs = observed_from_sim(7, "steady")
    o = obs["observation"]
    o["mask"] = [True] * len(o["mask"])
    assert build_input(obs) is None


def test_frames_after_freeze_do_not_change_input() -> None:
    obs = observed_from_sim(7, "lateral")
    inp = build_input(obs)
    assert inp is not None
    o = obs["observation"]
    for i in range(inp.freeze_index + 2, len(o["mask"])):
        o["visible_xy_or_null"][i] = [99.0, 99.0]
        o["mask"][i] = True
    assert build_input(obs) == inp


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_same_seed_same_input_and_prediction_across_maneuvers(maneuver: str) -> None:
    base = build_input(observed_from_sim(11, "steady"))
    other = build_input(observed_from_sim(11, maneuver))
    assert base is not None and other is not None
    assert other == base
    assert constant_velocity(other) == constant_velocity(base)


def test_constant_velocity_extrapolates_straight_line_exactly() -> None:
    ts = [round(k / 10, 1) for k in range(21)]
    obs: Json = {
        "static_local_map": {},
        "observation": {
            "timestamps": ts,
            "visible_xy_or_null": [[1.0 + 4.0 * t, 0.5 - 0.5 * t] for t in ts[:16]] + [None] * 5,
            "mask": [True] * 16 + [False] * 5,
        },
    }
    inp = build_input(obs)
    assert inp is not None
    pred = constant_velocity(inp)
    assert pred["velocity_xy"] == [4.0, -0.5]
    t_f = inp.t_freeze
    for h in pred["horizons"]:
        assert h["xy"] == [
            round(1.0 + 4.0 * (t_f + h["dt"]), 3),
            round(0.5 - 0.5 * (t_f + h["dt"]), 3),
        ]
        assert h["calibrated"] is False
    assert [h["dt"] for h in pred["horizons"]] == list(HORIZONS_S)
    radii = [h["radius_m"] for h in pred["horizons"]]
    assert radii == sorted(radii)
    assert pred["path"][0][0] == t_f
    assert len(pred["path"]) == 41


def test_hold_last_stays_at_last_sighting() -> None:
    inp = build_input(observed_from_sim(7, "steady"))
    assert inp is not None
    pred = hold_last(inp)
    last = list(inp.visible_xy[inp.freeze_index] or ())
    assert pred["predictor"] == "hold_last"
    assert all(row[1:] == last for row in pred["path"])
    assert all(h["xy"] == last for h in pred["horizons"])
    cv = constant_velocity(inp)
    assert [h["radius_m"] for h in pred["horizons"]] == [h["radius_m"] for h in cv["horizons"]]
    assert [r[0] for r in pred["path"]] == [r[0] for r in cv["path"]]


def test_lane_aware_follows_the_lane_and_hugs_it() -> None:
    inp = build_input(observed_from_sim(7, "steady"))
    assert inp is not None
    pred = lane_aware(inp)
    lane = next(b for b in inp.static_local_map["bands"] if b["name"] == "bike_lane")
    center = inp.static_local_map["bike_lane_center_y"]
    last = inp.visible_xy[inp.freeze_index]
    assert last is not None
    # Never moves backwards along the road, and drifts toward the lane center.
    xs = [r[1] for r in pred["path"]]
    assert xs == sorted(xs)
    assert abs(pred["path"][-1][2] - center) <= abs(last[1] - center) + 1e-9
    for h in pred["horizons"]:
        ys = [p[1] for p in h["polygon"]]
        assert min(ys) >= lane["y_min"] - 0.3 and max(ys) <= lane["y_max"] + 0.3
        assert h["calibrated"] is False


def test_lane_aware_needs_a_bike_lane() -> None:
    obs = observed_from_sim(7, "steady")
    obs["static_local_map"] = {**obs["static_local_map"], "bands": []}
    inp = build_input(obs)
    assert inp is not None
    with pytest.raises(ValueError):
        lane_aware(inp)
