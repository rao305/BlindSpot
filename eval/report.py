"""Print coverage and area for exported scenes.

Usage: python -m eval.report --scenes web/public/scenes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.geometry import Json

from .metrics import HorizonScore, aggregate, score_scene


def _load(path: Path) -> Json:
    data: Json = json.loads(path.read_text(encoding="utf-8"))
    return data


def score_dir(scenes: Path) -> list[HorizonScore]:
    index = _load(scenes / "index.json")
    rows: list[HorizonScore] = []
    for entry in index["scenes"]:
        d = scenes / entry["scene_id"]
        rows += score_scene(
            _load(d / "observed.json"), _load(d / "predictions.json"), _load(d / "truth.json")
        )
    return rows


def format_table(rows: list[HorizonScore]) -> str:
    lines = ["scene         predictor           dt   covered  area_m2"]
    for r in rows:
        lines.append(
            f"{r.scene_id:<13} {r.predictor:<19} {r.dt:<4} {'yes' if r.covered else 'no':<8} "
            f"{r.area_m2:.2f}"
        )
    lines.append("")
    lines.append("location_group         predictor           dt   n   coverage  mean_area_m2")
    for a in aggregate(rows):
        lines.append(
            f"{a['location_group']:<22} {a['predictor']:<19} {a['dt']:<4} {a['n']:<3} "
            f"{a['coverage']:<9.2f} {a['mean_area_m2']:.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score exported BlindSpot scenes.")
    ap.add_argument("--scenes", type=Path, default=Path("web/public/scenes"))
    args = ap.parse_args()
    print(format_table(score_dir(args.scenes)))


if __name__ == "__main__":
    main()
