"""Coverage and area on hand-built cases."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from eval.metrics import (
    HorizonScore,
    aggregate,
    point_in_polygon,
    polygon_area,
    region_area,
    region_contains,
    score_scene,
)
from eval.report import format_table, score_dir
from sim.geometry import Json

SCENES = Path(__file__).resolve().parents[1] / "web" / "public" / "scenes"
SQUARE = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


def test_polygon_area_and_orientation() -> None:
    assert polygon_area(SQUARE) == 4.0
    assert polygon_area(list(reversed(SQUARE))) == 4.0
    assert polygon_area([(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)]) == 6.0


@pytest.mark.parametrize(
    ("p", "inside"),
    [((1.0, 1.0), True), ((2.0, 1.0), True), ((2.1, 1.0), False), ((-0.1, -0.1), False)],
)
def test_point_in_polygon(p: tuple[float, float], inside: bool) -> None:
    assert point_in_polygon(p, SQUARE) is inside


def test_circle_region() -> None:
    h: Json = {"dt": 1.0, "xy": [0.0, 0.0], "radius_m": 1.0}
    assert region_area(h) == pytest.approx(math.pi)
    assert region_contains(h, (0.6, 0.8))
    assert not region_contains(h, (0.8, 0.8))


def test_polygon_region() -> None:
    h: Json = {"dt": 1.0, "polygon": [list(v) for v in SQUARE]}
    assert region_area(h) == 4.0
    assert region_contains(h, (1.5, 0.5))


def _scene(truth_at_2: list[float]) -> tuple[Json, Json, Json]:
    ts = [round(k / 10, 1) for k in range(31)]
    truth = [[t, 0.0] for t in ts]
    truth[ts.index(2.0)] = truth_at_2
    observed = {
        "scene_id": "s1",
        "location_group": "g1",
        "observation": {"timestamps": ts},
    }
    predictions = {
        "baselines": [
            {
                "predictor": "p",
                "t_freeze": 1.0,
                "horizons": [
                    {"dt": 1.0, "xy": [2.0, 0.0], "radius_m": 0.5},
                    {"dt": 5.0, "xy": [6.0, 0.0], "radius_m": 0.5},
                ],
            }
        ]
    }
    return observed, predictions, {"evaluation": {"truth_xy": truth}}


def test_score_scene_hits_and_misses_and_skips_past_end() -> None:
    hit = score_scene(*_scene([2.3, 0.0]))
    miss = score_scene(*_scene([2.6, 0.0]))
    assert [r.dt for r in hit] == [1.0]  # dt 5 is past the 3 s track
    assert hit[0].covered and not miss[0].covered
    assert hit[0].area_m2 == pytest.approx(math.pi * 0.25)


def test_aggregate_groups_by_location() -> None:
    rows = [
        HorizonScore("a", "g1", "p", 1.0, True, 1.0),
        HorizonScore("b", "g1", "p", 1.0, False, 3.0),
        HorizonScore("c", "g2", "p", 1.0, True, 2.0),
    ]
    out = aggregate(rows)
    assert [(a["location_group"], a["n"], a["coverage"], a["mean_area_m2"]) for a in out] == [
        ("g1", 2, 0.5, 2.0),
        ("g2", 1, 1.0, 2.0),
    ]


def test_report_runs_on_committed_scenes() -> None:
    rows = score_dir(SCENES)
    # 5 scenes (4 straight-road, 1 turning car) x 4 predictors x 3 horizons.
    assert len(rows) == 5 * 4 * 3
    assert {r.location_group for r in rows} == {"sim_straight_road_v1", "sim_turning_car_v1"}
    assert {r.predictor for r in rows} == {
        "constant_velocity",
        "hold_last",
        "lane_aware",
        "learned",
    }
    assert "coverage" in format_table(rows)


def test_lane_aware_draws_smaller_regions_without_losing_coverage() -> None:
    agg = {
        (a["predictor"], a["dt"]): a
        for a in aggregate(score_dir(SCENES))
        if a["location_group"] == "sim_straight_road_v1"
    }
    for dt in (1.0, 2.0):
        cv, lane = agg[("constant_velocity", dt)], agg[("lane_aware", dt)]
        assert lane["mean_area_m2"] < cv["mean_area_m2"]
        assert lane["coverage"] >= cv["coverage"]
