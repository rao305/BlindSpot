"""Session 1 pass checks: reproducibility, occlusion geometry, and no truth leakage."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from models.baselines import constant_velocity
from models.inputs import build_input
from sim.export import (
    DEFAULT_SEED,
    dumps,
    export_all,
    export_scene,
    observed_bundle,
    predictions_bundle,
)
from sim.geometry import Rect, line_of_sight_clear, segment_intersects_rect
from sim.scene import MANEUVERS, Scene, StaticMap, generate, visibility_mask

REPO = Path(__file__).resolve().parents[1]
SCENES_DIR = REPO / "web" / "public" / "scenes"


def _cv_bytes(observed: dict) -> str:
    return dumps(constant_velocity(build_input(observed)))


# --- reproducibility -------------------------------------------------------


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_same_seed_gives_identical_bytes(maneuver):
    assert export_scene(generate(11, maneuver)) == export_scene(generate(11, maneuver))


def test_different_seed_changes_the_track():
    assert generate(1, "steady").truth_xy != generate(2, "steady").truth_xy


def test_committed_scenes_match_a_fresh_export():
    """The JSON the viewer plays is exactly what the generator produces."""
    for rel, text in export_all(DEFAULT_SEED).items():
        assert (SCENES_DIR / rel).read_text(encoding="utf-8") == text, rel


def test_clock_is_10hz_for_10_seconds():
    ts = generate(3, "steady").timestamps
    assert len(ts) == 101 and ts[0] == 0.0 and ts[-1] == 10.0
    assert all(abs((b - a) - 0.1) < 1e-9 for a, b in zip(ts, ts[1:]))


# --- occlusion geometry ----------------------------------------------------


def test_no_blocker_means_no_occlusion():
    open_road = StaticMap(blockers=())
    for maneuver in MANEUVERS:
        assert all(visibility_mask(generate(5, maneuver, open_road)))


def test_segment_rect_cases():
    box = Rect(0.0, 0.0, 1.0, 1.0)
    assert segment_intersects_rect((-1.0, 0.5), (2.0, 0.5), box)  # straight through
    assert not segment_intersects_rect((-1.0, 2.0), (2.0, 2.0), box)  # passes above
    assert not segment_intersects_rect((-2.0, 0.5), (-1.0, 0.5), box)  # stops short
    assert segment_intersects_rect((0.5, 0.5), (3.0, 3.0), box)  # starts inside


def test_known_geometry_blocks_only_expected_frames():
    """Observer at the origin, 2 m wall at x = 5 spanning y in [2, 4], target moving
    along x = 10 upward at 1 m/s. The wall hides the target exactly while its
    sight line crosses the wall, i.e. for target y in [4, 8]."""
    wall = Rect(4.9, 2.0, 5.0, 4.0)
    ts = [k / 10 for k in range(101)]
    target = [(10.0, t) for t in ts]
    mask = [line_of_sight_clear((0.0, 0.0), p, [wall]) for p in target]
    hidden = [t for t, m in zip(ts, mask) if not m]
    # Sight line to (10, y) crosses x = 4.9 at y * 0.49 and x = 5.0 at y * 0.5.
    expected = [t for t in ts if 0.5 * t >= 2.0 - 1e-9 and 0.49 * t <= 4.0 + 1e-9]
    assert hidden == expected
    assert hidden[0] == pytest.approx(4.0) and hidden[-1] == pytest.approx(8.1)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_van_hides_the_cyclist_mid_ride(maneuver):
    mask = visibility_mask(generate(DEFAULT_SEED, maneuver))
    assert mask[0] and not all(mask), "cyclist should start visible and then be hidden"


# --- no truth leakage ------------------------------------------------------


def test_observed_bundle_carries_no_truth():
    scene = generate(DEFAULT_SEED, "stopping")
    files = export_scene(scene)
    observed = json.loads(files["observed.json"])
    assert "evaluation" not in observed and "truth_xy" not in files["observed.json"]
    hidden = [i for i, m in enumerate(observed["observation"]["mask"]) if not m]
    assert hidden and all(observed["observation"]["visible_xy_or_null"][i] is None for i in hidden)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_moving_hidden_truth_changes_nothing_the_predictor_sees(maneuver):
    """Push every hidden truth point farther along its sight line from the observer.
    It stays hidden (the ray still crosses the van), so what was visible is
    unchanged. Observed bytes, predictor input and predictions must not change."""
    scene = generate(DEFAULT_SEED, maneuver)
    mask = visibility_mask(scene)
    ox, oy = scene.static_map.observer
    moved = [
        p if m else (round(ox + 1.7 * (p[0] - ox), 3), round(oy + 1.7 * (p[1] - oy), 3))
        for p, m in zip(scene.truth_xy, mask)
    ]
    altered: Scene = replace(scene, truth_xy=moved)
    assert altered.truth_xy != scene.truth_xy
    assert visibility_mask(altered) == mask

    a, b = export_scene(scene), export_scene(altered)
    assert a["observed.json"] == b["observed.json"]
    assert a["predictions.json"] == b["predictions.json"]
    assert a["truth.json"] != b["truth.json"]


def test_hidden_maneuver_does_not_change_the_prediction():
    """Same seed, different hidden maneuver: identical input and prediction at freeze."""
    inputs, preds = set(), set()
    for maneuver in MANEUVERS:
        scene = generate(DEFAULT_SEED, maneuver)
        observed = observed_bundle(scene, visibility_mask(scene))
        inputs.add(dumps(build_input(observed).to_json()))
        preds.add(_cv_bytes(observed))
    assert len(inputs) == 1 and len(preds) == 1


def test_predictor_input_ignores_everything_after_freeze():
    scene = generate(DEFAULT_SEED, "steady")
    observed = observed_bundle(scene, visibility_mask(scene))
    inp = build_input(observed)
    tampered = json.loads(dumps(observed))
    obs = tampered["observation"]
    for i in range(inp.freeze_index + 2, len(obs["timestamps"])):  # frame f+1 stays hidden
        obs["visible_xy_or_null"][i] = [999.0, 999.0]
        obs["mask"][i] = True
    assert dumps(build_input(tampered).to_json()) == dumps(inp.to_json())
    assert _cv_bytes(tampered) == _cv_bytes(observed)


def test_predictor_refuses_a_bundle_with_truth():
    scene = generate(DEFAULT_SEED, "steady")
    observed = observed_bundle(scene, visibility_mask(scene))
    observed["evaluation"] = {"truth_xy": []}
    with pytest.raises(ValueError):
        build_input(observed)


# --- baseline sanity -------------------------------------------------------


def test_constant_velocity_extrapolates_a_straight_line_exactly():
    scene = generate(DEFAULT_SEED, "steady")
    ts = scene.timestamps
    straight = replace(scene, truth_xy=[(round(1.0 + 4.0 * t, 3), 0.75) for t in ts])
    pred = predictions_bundle(observed_bundle(straight, visibility_mask(straight)))
    cv = pred["baselines"][0]
    assert cv["velocity_xy"] == [4.0, 0.0]
    for h in cv["horizons"]:
        expected_x = 1.0 + 4.0 * (cv["t_freeze"] + h["dt"])
        assert h["xy"] == [pytest.approx(expected_x, abs=1e-3), 0.75]


def test_maneuver_label_only_appears_in_truth_files():
    for rel, text in export_all(DEFAULT_SEED).items():
        if rel.endswith("truth.json"):
            continue
        for maneuver in MANEUVERS:
            assert maneuver not in text, f"{maneuver!r} leaks into {rel}"
