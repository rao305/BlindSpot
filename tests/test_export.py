"""Scene bundle export: reproducibility and no truth leakage."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from models.inputs import build_input
from sim.export import (
    DEFAULT_SEED,
    dumps,
    export_all,
    export_scene,
    observed_bundle,
    predictions_bundle,
)
from sim.scene import MANEUVERS, generate, visibility_mask

SCENES_DIR = Path(__file__).resolve().parents[1] / "web" / "public" / "scenes"


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_same_seed_gives_identical_bytes(maneuver: str) -> None:
    assert export_scene(generate(11, maneuver)) == export_scene(generate(11, maneuver))


def test_dumps_is_canonical() -> None:
    assert dumps({"b": 1, "a": [1.5, None]}) == '{"a":[1.5,null],"b":1}\n'


def test_committed_scenes_match_a_fresh_export() -> None:
    """The JSON the viewer plays is exactly what the generator produces."""
    files = export_all(DEFAULT_SEED)
    on_disk = {p.relative_to(SCENES_DIR).as_posix() for p in SCENES_DIR.rglob("*.json")}
    assert on_disk == set(files)
    for rel, text in files.items():
        assert (SCENES_DIR / rel).read_text(encoding="utf-8") == text, rel


def test_observed_bundle_carries_no_truth() -> None:
    files = export_scene(generate(DEFAULT_SEED, "stopping"))
    observed = json.loads(files["observed.json"])
    assert "evaluation" not in observed and "truth_xy" not in files["observed.json"]
    obs = observed["observation"]
    hidden = [i for i, m in enumerate(obs["mask"]) if not m]
    assert hidden and all(obs["visible_xy_or_null"][i] is None for i in hidden)


@pytest.mark.parametrize("maneuver", MANEUVERS)
def test_moving_hidden_truth_changes_nothing_the_predictor_sees(maneuver: str) -> None:
    """Push each hidden point farther along its sight line from the observer.

    The ray still crosses the van, so it stays hidden. Observed and prediction
    bytes must not change; only truth does.
    """
    scene = generate(DEFAULT_SEED, maneuver)
    mask = visibility_mask(scene)
    ox, oy = scene.static_map.observer
    moved = [
        p if m else (round(ox + 1.7 * (p[0] - ox), 3), round(oy + 1.7 * (p[1] - oy), 3))
        for p, m in zip(scene.truth_xy, mask, strict=True)
    ]
    altered = replace(scene, truth_xy=moved)
    assert altered.truth_xy != scene.truth_xy
    assert visibility_mask(altered) == mask

    a, b = export_scene(scene), export_scene(altered)
    assert a["observed.json"] == b["observed.json"]
    assert a["predictions.json"] == b["predictions.json"]
    assert a["truth.json"] != b["truth.json"]


def test_hidden_maneuver_does_not_change_input_or_prediction() -> None:
    inputs, preds = set(), set()
    for maneuver in MANEUVERS:
        scene = generate(DEFAULT_SEED, maneuver)
        observed = observed_bundle(scene, visibility_mask(scene))
        inp = build_input(observed)
        assert inp is not None
        inputs.add(dumps(inp.to_json()))
        preds.add(dumps(predictions_bundle(observed)["baselines"]))
    assert len(inputs) == 1 and len(preds) == 1


def test_maneuver_label_only_appears_in_truth_files() -> None:
    for rel, text in export_all(DEFAULT_SEED).items():
        if rel.endswith("truth.json"):
            continue
        for maneuver in MANEUVERS:
            assert maneuver not in text, f"{maneuver!r} leaks into {rel}"


def test_index_is_sorted_and_has_no_titles() -> None:
    index = json.loads(export_all(DEFAULT_SEED)["index.json"])
    ids = [s["scene_id"] for s in index["scenes"]]
    assert ids == sorted(ids) and len(ids) == len(MANEUVERS) + 1  # plus the turning-car demo
    assert all(set(s) == {"scene_id", "label"} for s in index["scenes"])


def test_predictions_carry_every_predictor() -> None:
    files = export_scene(generate(DEFAULT_SEED, "steady"))
    preds = json.loads(files["predictions.json"])["baselines"]
    assert [p["predictor"] for p in preds] == [
        "constant_velocity",
        "hold_last",
        "lane_aware",
        "learned",
    ]


def test_exported_regions_are_calibrated_to_ninety_percent() -> None:
    for scene_dir in sorted(p for p in SCENES_DIR.iterdir() if p.is_dir()):
        preds = json.loads((scene_dir / "predictions.json").read_text(encoding="utf-8"))
        for b in preds["baselines"]:
            for h in b["horizons"]:
                assert h["calibrated"] is True and h["coverage_target"] == 0.9


def test_calibration_seeds_are_not_the_replay_seed() -> None:
    from sim.export import CALIBRATION_SEEDS, DEFAULT_SEED

    assert DEFAULT_SEED not in CALIBRATION_SEEDS
