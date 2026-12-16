import math

from models.baselines import constant_velocity
from models.inputs import build_input
from sim.export import observed_bundle
from sim.geometry import oriented_box, segment_intersects_convex
from sim.scene import visibility_mask
from sim.turning import LOCATION_GROUP, MANEUVER, YIELD_X, generate_turning, scene_id

SEED = 7


def _runs(mask: list[bool]) -> list[tuple[bool, int]]:
    out: list[tuple[bool, int]] = []
    for m in mask:
        if out and out[-1][0] == m:
            out[-1] = (m, out[-1][1] + 1)
        else:
            out.append((m, 1))
    return out


def test_convex_test_matches_box_cases() -> None:
    box = oriented_box((0.0, 0.0), math.pi / 4, 2.0, 2.0)
    assert segment_intersects_convex((-5.0, 0.0), (5.0, 0.0), box)
    assert segment_intersects_convex((0.0, 0.0), (0.1, 0.0), box)  # starts inside
    assert not segment_intersects_convex((-5.0, 3.0), (5.0, 3.0), box)
    assert segment_intersects_convex((-5.0, 0.0), (5.0, 0.0), tuple(reversed(box)))


def test_same_seed_same_scene() -> None:
    a, b = generate_turning(SEED), generate_turning(SEED)
    assert a.truth_xy == b.truth_xy
    assert a.moving_blockers == b.moving_blockers
    assert a.scene_id == scene_id(SEED) and MANEUVER not in a.scene_id


def test_visible_then_hidden_once_then_visible_again() -> None:
    for seed in range(20):
        runs = _runs(visibility_mask(generate_turning(seed)))
        assert [v for v, _ in runs] == [True, False, True], seed
        assert runs[0][1] >= 30, seed  # at least 3 s of riding to fit
        assert 10 <= runs[1][1] <= 30, seed  # hidden for 1 to 3 s


def test_cyclist_yields_and_never_touches_the_car() -> None:
    for seed in range(20):
        scene = generate_turning(seed)
        car = scene.moving_blockers[0].polygons
        xs = [p[0] for p in scene.truth_xy]
        for poly, x in zip(car, xs, strict=True):
            ys = [q[1] for q in poly]
            across = min(ys) < 1.5 and max(ys) > 0.0 and max(q[0] for q in poly) > YIELD_X
            if across:
                assert x <= YIELD_X + 1e-9, seed  # waits while the car is in the bike lane
        speeds = [(b - a) * 10 for a, b in zip(xs, xs[1:], strict=False)]
        assert min(speeds) < 0.5 * max(speeds), seed  # brakes hard for the car
        assert all(s >= -1e-9 for s in speeds), seed  # never rides backwards
        for poly, p in zip(car, scene.truth_xy, strict=True):
            # A short segment around the cyclist must stay clear of the car.
            assert not segment_intersects_convex((p[0] - 0.4, p[1]), (p[0] + 0.4, p[1]), poly)


def test_straight_line_guess_goes_through_the_stop() -> None:
    scene = generate_turning(SEED)
    inp = build_input(observed_bundle(scene, visibility_mask(scene)))
    assert inp is not None
    pred = constant_velocity(inp)
    h2 = next(h for h in pred["horizons"] if h["dt"] == 2.0)
    truth = scene.truth_xy[inp.freeze_index + 20]
    miss = math.dist(h2["xy"], truth)
    assert miss > h2["radius_m"] + 2.0  # the demo's point: the guess is well off


def test_observed_bundle_carries_the_car_but_not_the_truth() -> None:
    scene = generate_turning(SEED)
    mask = visibility_mask(scene)
    obs = observed_bundle(scene, mask)
    assert obs["location_group"] == LOCATION_GROUP
    car = obs["observation"]["moving_blockers"][0]
    assert car["kind"] == "car" and len(car["polygons"]) == len(scene.timestamps)
    assert MANEUVER not in str(obs)
    hidden = [
        p for p, m in zip(obs["observation"]["visible_xy_or_null"], mask, strict=True) if not m
    ]
    assert hidden and all(p is None for p in hidden)
