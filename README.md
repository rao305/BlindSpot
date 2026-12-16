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

Pick a scene, press Play. The view freezes when the van hides the cyclist and shows
the tracker line and its regions. Reveal loads the true path. Keys: Space plays or
pauses, R reveals, arrow keys step one frame.

## Checks

CI runs on every PR and on pushes to main: `ruff check`, `ruff format --check`,
`mypy` (strict) on the Python packages, `pytest`, and for the viewer `tsc --noEmit`
plus `vite build`. Run the same locally with:

```bash
python -m pip install pytest ruff mypy
ruff check . && ruff format --check . && mypy sim models eval tracks && python -m pytest -q
cd web && npm ci && npm run typecheck && npm run build
```
