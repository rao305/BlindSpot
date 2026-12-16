"""inD importer on a small made-up recording in the published file layout."""

import math
from pathlib import Path

import pytest

from tracks.ind import eligible_by_location, load, pilot_check, read_recording, resample

REC_META = (
    "recordingId,locationId,frameRate,speedLimit,orthoPxToMeter\n{rec},{loc},25,13.89,0.0127\n"
)
TRACKS_META = "recordingId,trackId,initialFrame,finalFrame,numFrames,width,length,class\n"
TRACKS_HEAD = "recordingId,trackId,frame,trackLifetime,xCenter,yCenter,heading\n"


def write_recording(
    root: Path, rec: str, loc: int, tracks: dict[int, tuple[str, list[int]]]
) -> None:
    """tracks: trackId -> (class, frames). Each track rides +x at 5 m/s from x = trackId."""
    (root / f"{rec}_recordingMeta.csv").write_text(REC_META.format(rec=int(rec), loc=loc))
    meta = TRACKS_META
    rows = TRACKS_HEAD
    for tid, (cls, frames) in tracks.items():
        meta += f"{int(rec)},{tid},{frames[0]},{frames[-1]},{len(frames)},0.6,1.8,{cls}\n"
        for i, fr in enumerate(frames):
            rows += f"{int(rec)},{tid},{fr},{i},{tid + 5 * fr / 25:.4f},{-2.0:.4f},0.0\n"
    (root / f"{rec}_tracksMeta.csv").write_text(meta)
    (root / f"{rec}_tracks.csv").write_text(rows)


def test_resample_by_timestamp_hits_the_10hz_grid() -> None:
    frames = list(range(0, 51))  # 2 s at 25 Hz
    xy = [(f * 0.2, 0.0) for f in frames]  # 5 m/s
    ts, pts = resample(frames, xy, 25.0)
    assert ts == tuple(round(k / 10, 1) for k in range(21))
    for t, (x, _) in zip(ts, pts, strict=True):
        assert math.isclose(x, 5 * t, abs_tol=1e-3)


def test_resample_starts_on_the_grid_after_an_odd_first_frame() -> None:
    ts, _ = resample(list(range(3, 30)), [(0.0, 0.0)] * 27, 25.0)
    assert ts[0] == 0.2  # frame 3 is 0.12 s, so the first grid time is 0.2 s


def test_resample_leaves_a_gap_where_frames_are_missing() -> None:
    frames = list(range(0, 26)) + list(range(40, 76))
    ts, _ = resample(frames, [(0.0, 0.0)] * len(frames), 25.0)
    assert 1.0 in ts and 1.6 in ts
    assert not any(1.0 < t < 1.6 for t in ts)


def test_reads_only_cyclists_with_location_and_ids(tmp_path: Path) -> None:
    write_recording(
        tmp_path,
        "07",
        2,
        {1: ("bicycle", list(range(0, 100))), 2: ("car", list(range(0, 100)))},
    )
    tracks = read_recording(tmp_path, "07")
    assert [t.track_id for t in tracks] == ["rec07-1"]
    assert tracks[0].location_group == "ind_location_2"
    assert math.isclose(tracks[0].xy[10][0], 1 + 5 * 1.0, abs_tol=1e-3)


def test_missing_column_is_a_clear_error(tmp_path: Path) -> None:
    write_recording(tmp_path, "01", 1, {1: ("bicycle", list(range(10)))})
    p = tmp_path / "01_tracks.csv"
    p.write_text(p.read_text().replace("xCenter", "x"))
    with pytest.raises(ValueError, match="xCenter"):
        read_recording(tmp_path, "01")


def test_counts_eligible_tracks_by_location_and_checks_the_pilot_bar(tmp_path: Path) -> None:
    long = list(range(0, 100))  # 4 s: eligible
    short = list(range(0, 60))  # 2.4 s: too short for 1 s + 2 s
    write_recording(tmp_path, "01", 1, {1: ("bicycle", long), 2: ("bicycle", short)})
    write_recording(tmp_path, "02", 2, {1: ("bicycle", long), 2: ("bicycle", long)})
    counts = eligible_by_location(load(tmp_path))
    assert counts == {"ind_location_1": 1, "ind_location_2": 2}
    problems = pilot_check(counts)
    assert any("need 100" in p for p in problems)
    assert any("cannot split" in p or "locations" in p for p in problems)


def test_pilot_bar_met_with_enough_tracks() -> None:
    counts = {f"ind_location_{i}": 40 for i in range(1, 5)}
    assert pilot_check(counts) == []
