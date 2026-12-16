# BlindSpot Replay

A replay tool that shows what a forecaster predicts when it loses sight of a cyclist.
A cyclist rides past a parked van, the van hides them from a fixed camera, a tracker
draws where it thinks they went, and **Reveal** shows the actual path.

The question I'm testing: at the same coverage of the true positions, can a model
narrow down where the cyclist reappears better than strong baselines?

This is offline forecasting and visualization. No vehicle control and no road-safety claim.

## Architecture

```
sim/      seeded 2D simulator (Python): road, van, camera, cyclist, line-of-sight masks
models/   predictors; they only ever see the observed prefix, the mask and the static map
eval/     coverage and region-area metrics per horizon
web/      static TypeScript + Vite + Canvas viewer that plays exported JSON bundles
tests/    reproducibility, geometry and leakage checks
docs/     architecture notes, ADRs, data audit and demo plan
```

Python is the source of truth for physics and masks. It exports small JSON bundles,
and the browser only plays them back. Truth lives in its own file that the viewer
fetches only when Reveal is pressed.

## Roadmap

- **v0.1 Replay MVP:** deterministic sim, constant-velocity baseline, browser replay with Reveal, leakage tests.
- **v0.2 Real tracks and baselines:** inD importer, location-held-out splits, controlled gaps, stronger baselines, coverage/area metrics.
- **v1.0 Model and demo:** a learned forecaster judged against the lane-aware baseline at matched coverage, plus the demo cut.

Progress is tracked in the GitHub milestones and issues.

## Run the replay

```bash
python -m sim.export --out web/public/scenes   # regenerate scene bundles (already committed)
cd web && npm ci && npm run dev                # open the printed local URL
```

Pick a scene, press Play. The view freezes when the cyclist is hidden and shows each
predictor's tracker line and regions side by side. Each region is sized to hold the
cyclist 90% of the time on 1,000 other simulated scenes (`python -m eval.calibrate`),
so a predictor that needs a bigger region to be right shows it. Reveal loads the true path. Keys:
Space plays or pauses, R reveals, arrow keys step one frame.

Four scenes are a cyclist behind a parked van. The fifth is the demo, our own version
of the preprint's Figure 1: a car overtakes the cyclist and turns right across the bike
lane, hiding them from a camera in an oncoming car. Hidden behind it, the cyclist brakes
for the car. Constant velocity and lane-aware send them straight on, through the car;
hold-last only covers the stop by drawing a circle about 19 m across. Reveal shows the
stop. The scene list is sorted by id so it does not hint which scene is which; the
demo is `#sim-0b26d438` with the default seed.

## Checks

CI runs on every PR and on pushes to main: `ruff check`, `ruff format --check`,
`mypy` (strict) on the Python packages, `pytest`, and for the viewer `tsc --noEmit`
plus `vite build`. Run the same locally with:

```bash
python -m pip install pytest ruff mypy
ruff check . && ruff format --check . && mypy sim models eval tracks && python -m pytest -q
cd web && npm ci && npm run typecheck && npm run build
```
