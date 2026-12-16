import pytest

from tracks.splits import SPLITS, assign_locations, check_disjoint, split_windows
from tracks.windows import Track, Window, cut_windows


def make_track(
    group: str, tid: str, n: int = 100, hz: float = 10.0, gap_at: int | None = None
) -> Track:
    ts = []
    t = 0.0
    for i in range(n):
        if gap_at is not None and i == gap_at:
            t += 1.0
        ts.append(round(t, 3))
        t += 1 / hz
    return Track(group, tid, tuple(ts), tuple((float(i), 0.0) for i in range(n)))


GROUPS = ["loc1", "loc2", "loc3", "loc4"]
TRACKS = [make_track(g, f"{g}-t{k}") for g in GROUPS for k in range(3)]


def test_windows_have_the_requested_shape() -> None:
    ws = cut_windows(make_track("a", "t", n=100), history_s=2.0, future_s=4.0, stride_s=1.0)
    assert ws
    for w in ws:
        assert w.freeze - w.start == 20 and w.end - w.freeze == 40
        assert w.end <= 99
    assert [w.start for w in ws] == list(range(0, 40, 10))


def test_windows_never_cross_a_gap() -> None:
    track = make_track("a", "t", n=150, gap_at=70)
    for w in cut_windows(track):
        assert w.end < 70 or w.start >= 70


def test_short_track_gives_no_windows() -> None:
    assert cut_windows(make_track("a", "t", n=30)) == []


def test_track_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        Track("a", "t", (0.0, 0.1), ((0.0, 0.0),))
    with pytest.raises(ValueError):
        Track("a", "t", (0.0, 0.0), ((0.0, 0.0), (1.0, 0.0)))


def test_assignment_is_deterministic_and_order_free() -> None:
    a = assign_locations(GROUPS, seed=3)
    assert a == assign_locations(list(reversed(GROUPS)), seed=3)
    assert sorted(a.values()) == ["calibration", "test", "train", "train"]


def test_assignment_needs_enough_locations() -> None:
    with pytest.raises(ValueError):
        assign_locations(GROUPS[:3])


def test_extra_locations_go_to_train() -> None:
    a = assign_locations([*GROUPS, "loc5"], seed=0)
    assert list(a.values()).count("train") == 3


@pytest.mark.parametrize("seed", range(5))
def test_no_location_or_track_in_two_splits(seed: int) -> None:
    out = split_windows(TRACKS, assign_locations(GROUPS, seed=seed))
    assert set(out) == set(SPLITS)
    assert all(out[s] for s in SPLITS)
    locs = {s: {w.location_group for w in out[s]} for s in SPLITS}
    tracks = {s: {(w.location_group, w.track_id) for w in out[s]} for s in SPLITS}
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            assert not locs[s1] & locs[s2]
            assert not tracks[s1] & tracks[s2]


def test_check_disjoint_catches_a_leak() -> None:
    w = Window("loc1", "t0", 0, 20, 60)
    with pytest.raises(ValueError, match="location"):
        check_disjoint({"train": [w], "test": [Window("loc1", "t9", 0, 20, 60)]})
    with pytest.raises(ValueError):
        check_disjoint({"train": [w], "test": [w]})


def test_split_rejects_duplicates_and_unassigned() -> None:
    a = assign_locations(GROUPS)
    with pytest.raises(ValueError, match="duplicate"):
        split_windows([TRACKS[0], TRACKS[0]], a)
    with pytest.raises(ValueError, match="no split"):
        split_windows([make_track("elsewhere", "t")], a)
