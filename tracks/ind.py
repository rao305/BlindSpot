"""Read inD recordings into cyclist tracks at 10 Hz.

Written against the inD format guide (version 1.1): each recording `XX` has
`XX_recordingMeta.csv`, `XX_tracksMeta.csv` and `XX_tracks.csv`. Only the columns
named below are read, by header name, so extra columns are ignored. Positions are
`xCenter`, `yCenter` in meters in the recording's local frame.

Resampling is by timestamp, not by frame index: a source frame `f` is at
`f / frameRate` seconds, and the 10 Hz grid is interpolated linearly between the two
source frames around each grid time. Where source frames are missing, the grid skips
that stretch, so the track keeps a gap that windowing will not cross.

Usage: python -m tracks.ind --root /path/to/inD/data
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from tracks.splits import assign_locations
from tracks.windows import Track, cut_windows

CYCLIST_CLASSES = ("bicycle",)
TARGET_HZ = 10
# Eligible: enough for one window of 1 s history and 2 s future (data audit, step 3).
ELIGIBLE_HISTORY_S = 1.0
ELIGIBLE_FUTURE_S = 2.0
# Pilot bar from the data audit.
PILOT_MIN_TRACKS = 100
PILOT_MIN_LOCATIONS = 3
PILOT_MIN_HELD_OUT = 25


def _rows(path: Path, needed: Iterable[str]) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(needed) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        yield from reader


def resample(
    frames: list[int], xy: list[tuple[float, float]], frame_rate: float, hz: int = TARGET_HZ
) -> tuple[tuple[float, ...], tuple[tuple[float, float], ...]]:
    """Linear resampling onto the k / hz grid, skipping stretches with missing frames."""
    if len(frames) != len(xy):
        raise ValueError("frames and xy differ in length")
    pairs = sorted(zip(frames, xy, strict=True))
    f = [a for a, _ in pairs]
    p = [b for _, b in pairs]
    ts_out: list[float] = []
    xy_out: list[tuple[float, float]] = []
    if not f:
        return (), ()
    eps = 1e-9
    k = math.ceil(f[0] / frame_rate * hz - eps)
    while (src := k / hz * frame_rate) <= f[-1] + eps:
        # Last source frame at or before src.
        j = bisect.bisect_right(f, src + eps) - 1
        if abs(src - f[j]) < eps:
            q = p[j]
        elif j + 1 < len(f) and f[j + 1] - f[j] == 1:
            u = src - f[j]
            q = (p[j][0] + (p[j + 1][0] - p[j][0]) * u, p[j][1] + (p[j + 1][1] - p[j][1]) * u)
        else:
            k += 1  # a missing source frame around this time: leave a gap
            continue
        ts_out.append(round(k / hz, 3))
        xy_out.append((round(q[0], 3), round(q[1], 3)))
        k += 1
    return tuple(ts_out), tuple(xy_out)


def read_recording(root: Path, recording: str) -> list[Track]:
    """Cyclist tracks of one recording, resampled to 10 Hz."""
    meta = next(_rows(root / f"{recording}_recordingMeta.csv", ("locationId", "frameRate")))
    frame_rate = float(meta["frameRate"])
    location = f"ind_location_{int(float(meta['locationId']))}"
    cyclists = {
        r["trackId"]
        for r in _rows(root / f"{recording}_tracksMeta.csv", ("trackId", "class"))
        if r["class"].strip().lower() in CYCLIST_CLASSES
    }
    frames: dict[str, list[int]] = {t: [] for t in cyclists}
    points: dict[str, list[tuple[float, float]]] = {t: [] for t in cyclists}
    for r in _rows(root / f"{recording}_tracks.csv", ("trackId", "frame", "xCenter", "yCenter")):
        tid = r["trackId"]
        if tid in cyclists:
            frames[tid].append(int(r["frame"]))
            points[tid].append((float(r["xCenter"]), float(r["yCenter"])))
    tracks = []
    for tid in sorted(cyclists, key=lambda s: int(s) if s.isdigit() else s):
        ts, xy = resample(frames[tid], points[tid], frame_rate)
        if ts:
            tracks.append(Track(location, f"rec{recording}-{tid}", ts, xy))
    return tracks


def recordings(root: Path) -> list[str]:
    return sorted(p.name.split("_")[0] for p in root.glob("*_recordingMeta.csv"))


def load(root: Path) -> list[Track]:
    out: list[Track] = []
    for rec in recordings(root):
        out.extend(read_recording(root, rec))
    return out


def eligible_by_location(tracks: Iterable[Track]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for tr in tracks:
        if cut_windows(tr, history_s=ELIGIBLE_HISTORY_S, future_s=ELIGIBLE_FUTURE_S):
            counts[tr.location_group] += 1
    return dict(sorted(counts.items()))


def pilot_check(counts: dict[str, int], seed: int = 0) -> list[str]:
    """Reasons the pilot bar is not met; empty when it is."""
    problems = []
    total = sum(counts.values())
    if total < PILOT_MIN_TRACKS:
        problems.append(f"{total} eligible cyclist tracks, need {PILOT_MIN_TRACKS}")
    if len(counts) < PILOT_MIN_LOCATIONS:
        problems.append(f"{len(counts)} locations, need {PILOT_MIN_LOCATIONS}")
    try:
        assignment = assign_locations(counts, seed=seed)
    except ValueError as err:
        problems.append(f"cannot split by location: {err}")
    else:
        held_out = sum(n for g, n in counts.items() if assignment[g] == "test")
        if held_out < PILOT_MIN_HELD_OUT:
            problems.append(f"held-out location has {held_out} tracks, need {PILOT_MIN_HELD_OUT}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description="Count eligible inD cyclist tracks by location.")
    ap.add_argument("--root", type=Path, required=True, help="folder with the XX_*.csv files")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    counts = eligible_by_location(load(args.root))
    for group, n in counts.items():
        print(f"{group:<20} {n:>5}")
    problems = pilot_check(counts, args.seed)
    print("pilot bar met" if not problems else "pilot bar not met: " + "; ".join(problems))


if __name__ == "__main__":
    main()
