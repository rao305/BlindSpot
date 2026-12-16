"""Read Argoverse 2 motion forecasting scenarios into cyclist tracks.

Each scenario is a folder `<scenario_id>/` holding `scenario_<scenario_id>.parquet`:
one row per object per timestep, sampled at 10 Hz for 11 s. Only the columns named
below are read. Positions are `position_x`, `position_y` in meters in the city frame.
A track that misses some timesteps keeps those gaps, so windowing will not cross them.

The location group is the scenario's city, so a location-held-out split holds out a
whole city. Reading parquet needs `pyarrow` (`pip install -e .[av2]`); nothing else in
the package does.

Argoverse 2 is CC BY-NC-SA 4.0 and for non-commercial use only. No Argoverse data is
kept in this repository.

Usage: python -m tracks.av2 --root /path/to/av2/motion-forecasting/train
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tracks.ind import eligible_by_location, pilot_check
from tracks.windows import Track

CYCLIST_TYPES = ("cyclist",)
HZ = 10
COLUMNS = (
    "scenario_id",
    "city",
    "track_id",
    "object_type",
    "timestep",
    "position_x",
    "position_y",
)


def _read_columns(path: Path) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    missing = set(COLUMNS) - names
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    table: dict[str, list[Any]] = pq.read_table(path, columns=list(COLUMNS)).to_pydict()
    return table


def tracks_from_rows(rows: dict[str, list[Any]]) -> list[Track]:
    """Cyclist tracks from one scenario's columns."""
    n = len(rows["track_id"])
    if n == 0:
        return []
    scenario = str(rows["scenario_id"][0])
    location = f"av2_{str(rows['city'][0]).strip().lower()}"
    steps: dict[str, dict[int, tuple[float, float]]] = {}
    for i in range(n):
        if str(rows["object_type"][i]).strip().lower() not in CYCLIST_TYPES:
            continue
        tid = str(rows["track_id"][i])
        step = int(rows["timestep"][i])
        point = (round(float(rows["position_x"][i]), 3), round(float(rows["position_y"][i]), 3))
        seen = steps.setdefault(tid, {})
        if step in seen and seen[step] != point:
            raise ValueError(f"track {tid} has two positions at timestep {step}")
        seen[step] = point
    tracks = []
    for tid in sorted(steps):
        ordered = sorted(steps[tid].items())
        ts = tuple(round(s / HZ, 3) for s, _ in ordered)
        xy = tuple(p for _, p in ordered)
        tracks.append(Track(location, f"{scenario}-{tid}", ts, xy))
    return tracks


def read_scenario(path: Path) -> list[Track]:
    return tracks_from_rows(_read_columns(path))


def scenario_files(root: Path) -> list[Path]:
    return sorted(root.glob("*/scenario_*.parquet"))


def iter_tracks(root: Path, limit: int | None = None) -> Iterator[Track]:
    for i, path in enumerate(scenario_files(root)):
        if limit is not None and i >= limit:
            return
        yield from read_scenario(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Count eligible Argoverse 2 cyclist tracks by city.")
    ap.add_argument("--root", type=Path, required=True, help="split folder of scenario folders")
    ap.add_argument("--limit", type=int, default=None, help="read at most this many scenarios")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    counts = eligible_by_location(iter_tracks(args.root, args.limit))
    for group, n in counts.items():
        print(f"{group:<20} {n:>5}")
    problems = pilot_check(counts, args.seed)
    print("pilot bar met" if not problems else "pilot bar not met: " + "; ".join(problems))


if __name__ == "__main__":
    main()
