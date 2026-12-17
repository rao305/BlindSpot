# Architecture

BlindSpot asks one question: when a cyclist goes behind a parked van, where will they
be when they come back into view? The repo answers it with a replay you can watch in a
browser, and every number in that replay comes from Python.

## Data flow

```
sim/ (seeded scene, line of sight)
  -> observed.json      what the observer saw, nulls while hidden
  -> truth.json         full path and maneuver, for scoring and Reveal only
models/ (reads observed.json only)
  -> predictions.json   tracker path and horizon regions
eval/                   scores predictions against truth.json
web/                    draws observed + predictions, fetches truth on Reveal
```

## Parts

- **`sim/`** generates a 10 s scene at 10 Hz in meters. One `random.Random(seed)` draws
  every parameter in a fixed order, so the same seed gives the same bytes. Occlusion is
  a straight line of sight from a fixed observer to the cyclist, tested against the van
  rectangle. `sim/gaps.py` adds controlled gaps: the cyclist is hidden for a fixed
  0.5, 1 or 2 s after the freeze frame (or not at all, as a control), measured by
  timestamp, so predictors can be compared at the same horizon. `sim/turning.py` is
  the demo scene: a car overtakes the cyclist and turns right across the bike lane,
  hiding the cyclist from a camera in an oncoming car; the cyclist brakes for it while
  hidden. Moving blockers are oriented boxes, one per frame, tested with the same line
  of sight, and they are part of the observed bundle because the camera can see them.
- **`models/`** builds the predictor input: the observed prefix up to the freeze frame
  (the last visible frame before the cyclist is first hidden), the visibility mask and
  the static map. Nothing else. Three baselines live here: constant velocity, hold
  last position, and lane-aware, which keeps the fitted speed but follows the bike
  lane and draws lane-shaped regions instead of circles. `models/learned.py` is a
  small learned forecaster: ridge regression from where the cyclist was over the last
  2 s to where they are 0.5, 1 and 2 s after the freeze, all in the cyclist's own
  frame, with elliptical regions sized from the training residuals.
- **`tracks/`** prepares real tracks: it cuts each track into windows (2 s of history,
  4 s of future, never across a gap in the timestamps) and assigns whole locations to
  train, calibration and test before any window is cut (ADR 0003). A check fails the
  split if any location or track lands in two splits. `tracks/ind.py` reads inD
  recordings into cyclist tracks at 10 Hz and counts eligible tracks per location.
  `tracks/av2.py` does the same for Argoverse 2 motion forecasting scenarios, with the
  city as the location group, so a held-out split holds out a whole city. It needs
  `pyarrow` (`pip install -e .[av2]`). Argoverse 2 is CC BY-NC-SA 4.0 and
  non-commercial only. None of its data files are kept in the repository; the demo media in
  `docs/media/` adapt its imagery under the same license (see `docs/media/NOTICE.md`).
- **`eval/`** scores predictions: whether the true point falls inside each horizon
  region (coverage), and the region's area. Results are reported per scene and per
  location group. Run `python -m eval.report --scenes web/public/scenes`.
  `eval/calibrate.py` sizes the regions by split conformal prediction: one scale per
  horizon, chosen on calibration scenes so the scaled regions cover the truth a set
  fraction of the time (90% by default) on fresh scenes. With equal coverage, the
  predictor with the smaller regions is the better one. Run `python -m eval.calibrate`.
  `eval/forecast.py` trains the learned forecaster, calibrates every predictor on a
  separate set and compares them on a third: separate seed ranges for simulated
  scenes, held-out locations for real tracks. Run `python -m eval.forecast --source
  sim`, or `--source av2 --root <split folder>` for Argoverse 2.
- **`web/`** is a Vite + TypeScript canvas viewer. It never computes a prediction. It
  plays the observed frames, freezes, draws the tracker path and regions, and asks for
  `truth.json` only when Reveal is pressed.

## Scene bundle

`observed.json` carries `schema_version`, `scene_id`, `source`, `location_group`,
`track_id`, `clock_hz`, `units`, `static_local_map` and an `observation` block with
`timestamps`, `visible_xy_or_null` and `mask`. `truth.json` carries an `evaluation`
block with `truth_xy`, the maneuver and the seed. `predictions.json` carries each
predictor's output. Bundles are written as canonical JSON (sorted keys, compact
separators, trailing newline), so a byte comparison is a real equality test.

## Guarantees the tests hold

- Same seed, same bytes.
- No blocker, no occlusion.
- Changing hidden truth (or the maneuver after the freeze) leaves the predictor input
  and the predictions byte-identical.
- The maneuver name appears only in truth files.

## Real data

Real cyclist tracks come from inD once access is granted (see `data-audit-ind.md`),
with Argoverse 2 as the fallback. Splits are made by location before windowing.

## Decisions

See `docs/adr/`.
