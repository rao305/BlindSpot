"""Export scenes as small JSON bundles for the browser viewer.

Each scene gets three files:
  observed.json     what a predictor may see: timestamps, visible positions or
                    null, the visibility mask and the static map. No truth.
  predictions.json  baseline outputs, computed from observed.json alone.
  truth.json        the evaluation section: full ground-truth track and the
                    maneuver label. The viewer fetches it only on Reveal.

Usage: python -m sim.export --out web/public/scenes
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from models.baselines import BASELINES
from models.inputs import PredictorInput, build_input
from models.trained import sim_model

from .geometry import Json
from .scene import CLOCK_HZ, MANEUVERS, Scene, generate, visibility_mask
from .turning import generate_turning

SCHEMA_VERSION = 1
DEFAULT_SEED = 7
# Regions in the exported predictions are sized on other simulated scenes, so the
# replay shows honest sizes: they hold the cyclist this often on scenes not shown.
CALIBRATION_COVERAGE = 0.9
CALIBRATION_SEEDS = range(1000, 1200)

Scales = dict[str, dict[float, float]]


def predictors() -> list[tuple[str, Callable[[PredictorInput], Json]]]:
    """Every predictor the replay shows: the baselines, then the learned forecaster."""
    out: list[tuple[str, Callable[[PredictorInput], Json]]] = [(f.__name__, f) for f in BASELINES]
    out.append(("learned", sim_model()))
    return out


def dumps(obj: object) -> str:
    """Canonical JSON: same object, same bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def observed_bundle(scene: Scene, mask: list[bool]) -> Json:
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene.scene_id,
        "source": "simulated",
        "label": "simulated",
        "location_group": scene.location_group,
        "track_id": "cyclist-0",
        "clock_hz": CLOCK_HZ,
        "units": "m",
        "static_local_map": scene.static_map.to_json(),
        "observation": {
            "timestamps": scene.timestamps,
            "visible_xy_or_null": [
                list(p) if m else None for p, m in zip(scene.truth_xy, mask, strict=True)
            ],
            "mask": mask,
            # Things that block the view and move. Visible to the camera, so observed.
            "moving_blockers": [m.to_json() for m in scene.moving_blockers],
        },
    }


def truth_bundle(scene: Scene) -> Json:
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene.scene_id,
        "evaluation": {
            "maneuver": scene.maneuver,
            "seed": scene.seed,
            "truth_xy": [list(p) for p in scene.truth_xy],
        },
    }


@lru_cache(maxsize=1)
def calibration_scales() -> Scales:
    """Per predictor, per horizon scale from `eval.calibrate` on CALIBRATION_SEEDS."""
    # Imported here: eval.calibrate builds its examples with this module.
    from eval.calibrate import calibrate, sim_examples

    examples = sim_examples(CALIBRATION_SEEDS)
    return {name: calibrate(f, examples, CALIBRATION_COVERAGE) for name, f in predictors()}


def predictions_bundle(observed: Json, scales: Scales | None = None) -> Json:
    """Every predictor's output for one scene; regions scaled when `scales` is given."""
    from eval.calibrate import apply

    inp = build_input(observed)
    preds = [f(inp) for _, f in predictors()] if inp is not None else []
    if scales is not None:
        preds = [apply(p, scales[p["predictor"]], CALIBRATION_COVERAGE) for p in preds]
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": observed["scene_id"],
        "baselines": preds,
    }


def export_scene(scene: Scene) -> dict[str, str]:
    """File name -> file contents for one scene."""
    observed = observed_bundle(scene, visibility_mask(scene))
    return {
        "observed.json": dumps(observed),
        "predictions.json": dumps(predictions_bundle(observed, calibration_scales())),
        "truth.json": dumps(truth_bundle(scene)),
    }


def export_all(seed: int = DEFAULT_SEED) -> dict[str, str]:
    """Relative path -> contents for the full scene set plus an index."""
    files: dict[str, str] = {}
    index: list[dict[str, str]] = []
    scenes = [generate(seed, m) for m in MANEUVERS] + [generate_turning(seed)]
    for scene in scenes:
        for name, text in export_scene(scene).items():
            files[f"{scene.scene_id}/{name}"] = text
        index.append({"scene_id": scene.scene_id, "label": "simulated"})
    # Sorted by id so the list order does not give away which maneuver is which.
    index.sort(key=lambda e: e["scene_id"])
    files["index.json"] = dumps({"schema_version": SCHEMA_VERSION, "scenes": index})
    return files


def write(out_dir: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export BlindSpot scene bundles.")
    ap.add_argument("--out", type=Path, default=Path("web/public/scenes"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    files = export_all(args.seed)
    write(args.out, files)
    print(f"wrote {len(files)} files to {args.out}")


if __name__ == "__main__":
    main()
