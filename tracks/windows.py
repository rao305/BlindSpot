"""Cut fixed-length windows out of long tracks.

A window is a stretch of one track: `history_s` of observed past up to the freeze
point, then `future_s` of future that only the scorer sees. Windows never cross a
gap in the track's timestamps, so every window is a clean, evenly sampled stretch.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.geometry import Point


@dataclass(frozen=True)
class Track:
    location_group: str
    track_id: str
    timestamps: tuple[float, ...]
    xy: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.timestamps) != len(self.xy):
            raise ValueError("timestamps and xy differ in length")
        if any(b <= a for a, b in zip(self.timestamps, self.timestamps[1:], strict=False)):
            raise ValueError("timestamps must increase")


@dataclass(frozen=True)
class Window:
    location_group: str
    track_id: str
    start: int  # first history frame
    freeze: int  # last history frame
    end: int  # last future frame, inclusive

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.location_group, self.track_id, self.start)


def _runs(timestamps: tuple[float, ...], hz: float) -> list[tuple[int, int]]:
    """Index ranges [lo, hi] with no gap longer than 1.5 frames."""
    if not timestamps:
        return []
    limit = 1.5 / hz
    runs = []
    lo = 0
    for i in range(1, len(timestamps)):
        if timestamps[i] - timestamps[i - 1] > limit:
            runs.append((lo, i - 1))
            lo = i
    runs.append((lo, len(timestamps) - 1))
    return runs


def cut_windows(
    track: Track,
    *,
    hz: float = 10.0,
    history_s: float = 2.0,
    future_s: float = 4.0,
    stride_s: float = 1.0,
) -> list[Window]:
    if min(hz, history_s, future_s, stride_s) <= 0:
        raise ValueError("hz, history_s, future_s and stride_s must be positive")
    n_hist = round(history_s * hz)
    n_fut = round(future_s * hz)
    stride = max(1, round(stride_s * hz))
    out = []
    for lo, hi in _runs(track.timestamps, hz):
        start = lo
        while start + n_hist + n_fut <= hi:
            out.append(
                Window(
                    track.location_group,
                    track.track_id,
                    start,
                    start + n_hist,
                    start + n_hist + n_fut,
                )
            )
            start += stride
    return out
