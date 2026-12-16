"""Controlled occlusion gaps.

Line-of-sight gaps depend on the scene: a fast rider is hidden for less time than
a slow one. To compare predictors at a fixed horizon, we also hide the cyclist for
a set length of time after an anchor frame, whatever the geometry says.

Gaps are applied by timestamp, not by frame index, so they stay correct for real
tracks whose clocks jitter or skip frames. A gap of 0 s is the no-gap control.
"""

from __future__ import annotations

from .scene import Scene, visibility_mask

GAPS_S = (0.0, 0.5, 1.0, 2.0)
# Timestamps are rounded to 0.1 s, so compare with a little slack.
_EPS = 1e-6


def gap_mask(timestamps: list[float], t_anchor: float, gap_s: float) -> list[bool]:
    """Visible everywhere except the frames in (t_anchor, t_anchor + gap_s]."""
    if gap_s < 0:
        raise ValueError(f"gap_s must be >= 0, got {gap_s}")
    t_end = t_anchor + gap_s
    return [not (t_anchor + _EPS < t <= t_end + _EPS) for t in timestamps]


def natural_anchor(scene: Scene) -> float:
    """Time of the last visible frame before the van first hides the cyclist."""
    mask = visibility_mask(scene)
    seen = False
    for i, visible in enumerate(mask):
        if visible:
            seen = True
        elif seen:
            return scene.timestamps[i - 1]
    raise ValueError("cyclist is never hidden after first being seen")


def controlled_masks(scene: Scene, gaps_s: tuple[float, ...] = GAPS_S) -> dict[float, list[bool]]:
    """One mask per gap length, all anchored at the scene's natural freeze frame."""
    t0 = natural_anchor(scene)
    return {g: gap_mask(scene.timestamps, t0, g) for g in gaps_s}
