"""Build predictor inputs from the observed bundle only.

Metadata such as the scene id is left out on purpose: a predictor gets the
observed prefix, the mask and the static map, nothing else.

The observed bundle (``observed.json``) never contains truth. On top of that, the
input stops at the freeze frame: the last visible frame before the cyclist is
first hidden. Nothing after that frame can influence a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.geometry import Json, Point


@dataclass(frozen=True)
class PredictorInput:
    freeze_index: int
    t_freeze: float
    timestamps: tuple[float, ...]
    visible_xy: tuple[Point | None, ...]
    mask: tuple[bool, ...]
    static_local_map: Json

    def to_json(self) -> Json:
        return {
            "freeze_index": self.freeze_index,
            "t_freeze": self.t_freeze,
            "timestamps": list(self.timestamps),
            "visible_xy_or_null": [list(p) if p is not None else None for p in self.visible_xy],
            "mask": list(self.mask),
            "static_local_map": self.static_local_map,
        }


def freeze_index(mask: list[bool]) -> int | None:
    """Index of the last visible frame before the first hidden frame.

    Returns None if the cyclist is never hidden after first being seen.
    """
    seen = False
    for i, visible in enumerate(mask):
        if visible:
            seen = True
        elif seen:
            return i - 1
    return None


def build_input(observed: Json) -> PredictorInput | None:
    """Predictor input for the first occlusion in an observed bundle."""
    if "evaluation" in observed or "truth_xy" in observed:
        raise ValueError("observed bundle must not contain truth")
    obs = observed["observation"]
    f = freeze_index(obs["mask"])
    if f is None:
        return None
    return PredictorInput(
        freeze_index=f,
        t_freeze=float(obs["timestamps"][f]),
        timestamps=tuple(obs["timestamps"][: f + 1]),
        visible_xy=tuple(
            (float(p[0]), float(p[1])) if p is not None else None
            for p in obs["visible_xy_or_null"][: f + 1]
        ),
        mask=tuple(obs["mask"][: f + 1]),
        static_local_map=observed["static_local_map"],
    )
