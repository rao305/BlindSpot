"""Controlled gaps: length by timestamp, untouched prefix, no-gap control."""

from __future__ import annotations

import pytest

from models.inputs import build_input
from sim.export import observed_bundle
from sim.gaps import GAPS_S, controlled_masks, gap_mask, natural_anchor
from sim.scene import MANEUVERS, generate, timestamps


def hidden_times(ts: list[float], mask: list[bool]) -> list[float]:
    return [t for t, m in zip(ts, mask, strict=True) if not m]


@pytest.mark.parametrize("gap", [0.5, 1.0, 2.0])
def test_gap_hides_exactly_that_span(gap: float) -> None:
    ts = timestamps()
    mask = gap_mask(ts, 3.0, gap)
    hidden = hidden_times(ts, mask)
    assert hidden[0] == pytest.approx(3.1)
    assert hidden[-1] == pytest.approx(3.0 + gap)
    assert len(hidden) == round(gap * 10)
    # Contiguous: once visible again, it stays visible.
    first, last = ts.index(hidden[0]), ts.index(hidden[-1])
    assert not any(mask[first : last + 1]) and all(mask[last + 1 :])


def test_no_gap_control_is_all_visible() -> None:
    assert all(gap_mask(timestamps(), 3.0, 0.0))


def test_gap_uses_timestamps_not_frame_index() -> None:
    # Irregular clock: a dropped frame and some jitter.
    ts = [0.0, 0.1, 0.2, 0.35, 0.4, 0.6, 0.7, 0.81, 0.9, 1.0]
    mask = gap_mask(ts, 0.2, 0.5)
    assert hidden_times(ts, mask) == [0.35, 0.4, 0.6, 0.7]
    assert mask[ts.index(0.81)]


def test_negative_gap_is_rejected() -> None:
    with pytest.raises(ValueError):
        gap_mask(timestamps(), 1.0, -0.1)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_visible_prefix_and_input_are_untouched(maneuver: str) -> None:
    scene = generate(7, maneuver)
    t0 = natural_anchor(scene)
    masks = controlled_masks(scene)
    assert set(masks) == set(GAPS_S)
    k = scene.timestamps.index(t0)
    inputs = []
    for gap, mask in masks.items():
        assert all(mask[: k + 1]), gap
        if gap > 0:
            inp = build_input(observed_bundle(scene, mask))
            assert inp is not None and inp.t_freeze == t0
            inputs.append(inp)
    # Every gap length gives the predictor the same input.
    assert all(i == inputs[0] for i in inputs)


def test_anchor_matches_line_of_sight_freeze() -> None:
    scene = generate(7, "steady")
    inp = build_input(observed_bundle(scene, controlled_masks(scene)[2.0]))
    assert inp is not None
    assert natural_anchor(scene) == inp.t_freeze
