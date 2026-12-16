import math

import pytest

from eval.calibrate import (
    Predictor,
    apply,
    calibrate,
    conformal_scale,
    evaluate,
    nonconformity,
    sim_examples,
)
from eval.metrics import region_contains
from models.baselines import constant_velocity, lane_aware


def test_conformal_scale_is_the_right_order_statistic() -> None:
    scores = [float(i) for i in range(1, 20)]  # n = 19
    assert conformal_scale(scores, 0.9) == 18.0  # ceil(20 * 0.9) = 18th smallest
    assert conformal_scale(reversed(scores), 0.5) == 10.0
    with pytest.raises(ValueError):
        conformal_scale([1.0, 2.0], 0.9)  # too few for 90%
    with pytest.raises(ValueError):
        conformal_scale(scores, 1.0)


def test_nonconformity_is_the_scale_that_just_contains_the_truth() -> None:
    circle = {"dt": 1.0, "xy": [0.0, 0.0], "radius_m": 2.0}
    assert nonconformity(circle, (3.0, 4.0)) == pytest.approx(2.5)
    square = {
        "dt": 1.0,
        "xy": [0.0, 0.0],
        "radius_m": 1.0,
        "polygon": [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]],
    }
    assert nonconformity(square, (3.0, 0.5)) == pytest.approx(3.0, abs=1e-6)
    assert nonconformity(square, (0.2, 0.1)) == pytest.approx(0.2, abs=1e-6)
    assert (
        nonconformity(
            {**square, "polygon": [[x * 1e-6, y * 1e-6] for x, y in square["polygon"]]}, (1e4, 0.0)
        )
        == math.inf
    )


def test_scaled_region_contains_its_own_calibration_point() -> None:
    examples = sim_examples(range(30))
    for f in (constant_velocity, lane_aware):
        ex = examples[0]
        pred = f(ex.inp)
        for h in pred["horizons"]:
            truth = ex.truth_after(h["dt"])
            assert truth is not None
            s = nonconformity(h, truth) * 1.001
            scaled = apply({"horizons": [h]}, {h["dt"]: s}, 0.9)["horizons"][0]
            assert region_contains(scaled, truth)
            assert scaled["calibrated"] is True and scaled["coverage_target"] == 0.9


@pytest.mark.parametrize("predictor", [constant_velocity, lane_aware])
def test_calibrated_regions_cover_about_the_target_on_fresh_scenes(predictor: Predictor) -> None:
    cal = sim_examples(range(1000, 1200))
    test = sim_examples(range(2000, 2200))
    scales = calibrate(predictor, cal, 0.9)
    assert set(scales) == {0.5, 1.0, 2.0}
    for dt, (n, cov, area) in evaluate(predictor, scales, test, 0.9).items():
        assert n >= 900, dt
        assert 0.84 <= cov <= 0.97, (dt, cov)
        assert area > 0


def test_lane_aware_needs_less_area_than_constant_velocity_at_two_seconds() -> None:
    cal = sim_examples(range(1000, 1200))
    test = sim_examples(range(2000, 2200))
    areas = {}
    for f in (constant_velocity, lane_aware):
        areas[f.__name__] = evaluate(f, calibrate(f, cal, 0.9), test, 0.9)[2.0][2]
    assert areas["lane_aware"] < areas["constant_velocity"]
