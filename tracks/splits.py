"""Assign whole locations to splits before any window is cut (ADR 0003).

A track belongs to exactly one location, so holding out locations also holds out
tracks. `check_disjoint` proves it on the result rather than trusting the code path.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from tracks.windows import Track, Window, cut_windows

SPLITS = ("train", "calibration", "test")
DEFAULT_COUNTS = {"train": 2, "calibration": 1, "test": 1}


def assign_locations(
    groups: Iterable[str],
    *,
    seed: int = 0,
    counts: Mapping[str, int] = DEFAULT_COUNTS,
) -> dict[str, str]:
    """Map each location group to a split, deterministically.

    Groups are ordered by a seeded hash, so the result depends on the seed and the set
    of groups, not on input order. Extra groups beyond the counts go to train.
    """
    unique = sorted(set(groups))
    if set(counts) - set(SPLITS):
        raise ValueError(f"unknown split in counts: {sorted(set(counts) - set(SPLITS))}")
    needed = sum(counts.values())
    if len(unique) < needed:
        raise ValueError(f"need {needed} location groups, got {len(unique)}")

    def rank(g: str) -> str:
        return hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()

    ordered = sorted(unique, key=rank)
    out: dict[str, str] = {}
    i = 0
    for split in ("test", "calibration", "train"):
        for g in ordered[i : i + counts.get(split, 0)]:
            out[g] = split
        i += counts.get(split, 0)
    for g in ordered[i:]:
        out[g] = "train"
    return dict(sorted(out.items()))


def split_windows(
    tracks: Iterable[Track],
    assignment: Mapping[str, str],
    **window_kw: float,
) -> dict[str, list[Window]]:
    out: dict[str, list[Window]] = {s: [] for s in SPLITS}
    seen: set[tuple[str, str]] = set()
    for track in tracks:
        ident = (track.location_group, track.track_id)
        if ident in seen:
            raise ValueError(f"duplicate track {ident}")
        seen.add(ident)
        if track.location_group not in assignment:
            raise ValueError(f"location {track.location_group!r} has no split")
        out[assignment[track.location_group]].extend(cut_windows(track, **window_kw))
    for windows in out.values():
        windows.sort(key=lambda w: w.key)
    check_disjoint(out)
    return out


def check_disjoint(splits: Mapping[str, list[Window]]) -> None:
    """Raise if any location or track appears in two splits."""
    loc_split: dict[str, str] = {}
    track_split: dict[tuple[str, str], str] = {}
    for split, windows in splits.items():
        for w in windows:
            prev = loc_split.setdefault(w.location_group, split)
            if prev != split:
                raise ValueError(f"location {w.location_group!r} is in both {prev} and {split}")
            ident = (w.location_group, w.track_id)
            prev = track_split.setdefault(ident, split)
            if prev != split:
                raise ValueError(f"track {ident!r} is in both {prev} and {split}")
