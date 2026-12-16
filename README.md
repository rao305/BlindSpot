# BlindSpot Replay

A replay tool that shows what a forecaster predicts when it loses sight of a cyclist.
A cyclist rides past a parked van, the van hides them from a fixed camera, a simple
tracker draws where it thinks they went, and **Reveal** shows the actual path.

The engineering question: at the same coverage of the true positions, can a model
narrow down where the cyclist reappears better than strong baselines?

This is offline forecasting and visualization. No vehicle control and no road-safety claim.

## Status: session 1

- `sim/` seeded 2D simulator: one road with a bike lane, one parked van, one fixed
  camera, one cyclist. 10 Hz clock, meters, line-of-sight occlusion against the van.
  Four hidden maneuvers (steady, slowing, stopping, lateral shift) that share an
  identical visible start for a given seed.
- `models/` predictor inputs built from the observed bundle only, plus a
  constant-velocity baseline (velocity fit over the last 1 s seen).
- `web/` static TypeScript + Vite + Canvas viewer. No backend.
- `tests/` reproducibility, occlusion geometry and no-leakage checks.
- `docs/data-audit-ind.md` what inD access takes and what to count once it arrives.

## Run it

```bash
# Python (3.10+). No runtime dependencies; pytest for the tests.
python -m pip install pytest
python -m pytest -q

# Regenerate the scene bundles the viewer plays (output is committed).
python -m sim.export --out web/public/scenes

# Viewer
cd web
npm install
npm run dev        # open the printed localhost URL
npm run build      # static site in web/dist
```

Viewer keys: Space play/pause, Left/Right step 0.1 s, R reveal. The scene id in the
URL hash is shareable, e.g. `#sim-c840e400`.

## Scene bundle

Each scene in `web/public/scenes/<scene_id>/` has three files:

| File | Contents | Who reads it |
| --- | --- | --- |
| `observed.json` | `scene_id`, `source`, `location_group`, `track_id`, `timestamps`, `visible_xy_or_null`, `mask`, `static_local_map` | predictors and the viewer |
| `predictions.json` | baseline output computed from `observed.json` alone | the viewer |
| `truth.json` | `evaluation.truth_xy` and the maneuver label | the viewer, only after Reveal |

Scene ids are hashes, so neither the id nor the scene list gives away the maneuver.
Predictor input stops at the freeze frame (the last visible frame before the first
occlusion) and carries no metadata.

## Leakage rules the tests enforce

- Same seed gives byte-identical bundles, and the committed bundles match a fresh export.
- With no blocker there is no occlusion; a known wall hides exactly the expected frames.
- Moving every hidden truth point farther along its sight line keeps it hidden and
  leaves `observed.json`, the predictor input and the predictions byte-identical.
- Different hidden maneuvers with the same seed give the same predictor input and prediction.
- The maneuver label appears only in `truth.json`.

## Next

Controlled gaps of 0.5, 1 and 2 s with a no-gap control, a hold-last-position
baseline, a lane-aware baseline, then real tracks (inD) split by location.
