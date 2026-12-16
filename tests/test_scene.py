"""Scene generator and occlusion geometry."""

from __future__ import annotations

from itertools import pairwise

import pytest

from sim.geometry import Rect, line_of_sight_clear, segment_intersects_rect
from sim.scene import MANEUVERS, ONSET_MIN_S, StaticMap, generate, scene_id, visibility_mask

SEED = 7


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_same_seed_gives_the_same_track(maneuver):
    assert generate(11, maneuver).truth_xy == generate(11, maneuver).truth_xy


def test_different_seed_changes_the_track():
    assert generate(1, "steady").truth_xy != generate(2, "steady").truth_xy


def test_clock_is_10hz_for_10_seconds():
    ts = generate(3, "steady").timestamps
    assert len(ts) == 101 and ts[0] == 0.0 and ts[-1] == 10.0
    assert all(abs((b - a) - 0.1) < 1e-9 for a, b in pairwise(ts))


def test_maneuvers_share_the_track_until_onset():
    scenes = [generate(SEED, m) for m in MANEUVERS]
    onset = scenes[0].params["onset"]
    assert onset >= ONSET_MIN_S
    n = sum(1 for t in scenes[0].timestamps if t <= onset)
    prefixes = {tuple(s.truth_xy[:n]) for s in scenes}
    assert len(prefixes) == 1


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_van_hides_the_cyclist_before_the_maneuver_starts(maneuver):
    scene = generate(SEED, maneuver)
    mask = visibility_mask(scene)
    first_hidden = mask.index(False)
    assert mask[0] and all(mask[:first_hidden])
    assert scene.timestamps[first_hidden] < scene.params["onset"]


def test_stopping_cyclist_stops_behind_the_van():
    scene = generate(SEED, "stopping")
    assert scene.truth_xy[-1] == scene.truth_xy[-10]
    assert 11.0 < scene.truth_xy[-1][0] < 25.0


def test_scene_id_does_not_reveal_the_maneuver():
    for m in MANEUVERS:
        sid = scene_id(SEED, m)
        assert sid.startswith("sim-") and m not in sid
    assert len({scene_id(SEED, m) for m in MANEUVERS}) == len(MANEUVERS)


def test_unknown_maneuver_is_rejected():
    with pytest.raises(ValueError):
        generate(SEED, "wheelie")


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
    assert segment_intersects_rect((0.5, -1.0), (0.5, 2.0), box)  # vertical through


def test_known_geometry_blocks_only_expected_frames():
    """Camera at the origin, a thin wall at x in [4.9, 5.0] spanning y in [2, 4], and a
    target moving up the line x = 10 at 1 m/s. The sight line to (10, y) crosses
    x = 4.9 at 0.49 y and x = 5.0 at 0.5 y, so the wall hides the target exactly
    while 0.5 y >= 2 and 0.49 y <= 4."""
    wall = Rect(4.9, 2.0, 5.0, 4.0)
    ts = [k / 10 for k in range(101)]
    mask = [line_of_sight_clear((0.0, 0.0), (10.0, t), [wall]) for t in ts]
    hidden = [t for t, m in zip(ts, mask, strict=True) if not m]
    expected = [t for t in ts if 0.5 * t >= 2.0 - 1e-9 and 0.49 * t <= 4.0 + 1e-9]
    assert hidden == expected
    assert hidden[0] == pytest.approx(4.0) and hidden[-1] == pytest.approx(8.1)
