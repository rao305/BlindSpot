"""The learned forecaster the replay uses, trained on simulated scenes only.

The weights live in `learned_sim.json` next to this file so the export is fast and
reproducible. They come from the training seeds alone; the export calibrates on
other seeds and the replay shows yet another seed. Rebuild with
`python -m models.trained`, and a test checks that the file matches a fresh fit.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from sim.geometry import Json

from .learned import LearnedForecaster

SIM_MODEL_PATH = Path(__file__).with_name("learned_sim.json")
SIM_TRAIN_SEEDS = range(2000, 2400)


def train_sim_model() -> LearnedForecaster:
    # Imported here: eval builds its examples with models.
    from eval.calibrate import sim_examples
    from eval.forecast import training_pairs
    from models.learned import fit

    return fit(training_pairs(sim_examples(SIM_TRAIN_SEEDS)))


def model_json(model: LearnedForecaster) -> str:
    def rounded(obj: Json) -> Json:
        if isinstance(obj, float):
            return round(obj, 9)
        if isinstance(obj, list):
            return [rounded(x) for x in obj]
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        return obj

    return json.dumps(rounded(model.to_json()), indent=2, sort_keys=True) + "\n"


@lru_cache(maxsize=1)
def sim_model() -> LearnedForecaster:
    return LearnedForecaster.from_json(json.loads(SIM_MODEL_PATH.read_text(encoding="utf-8")))


def main() -> None:
    SIM_MODEL_PATH.write_text(model_json(train_sim_model()), encoding="utf-8", newline="\n")
    print(f"wrote {SIM_MODEL_PATH}")


if __name__ == "__main__":
    main()
