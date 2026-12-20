# BlindSpot

**Where is the cyclist the car can't see?**

When a parked van or a turning car hides a cyclist, a typical tracker keeps one guess:
the cyclist carries on at their last speed and heading. BlindSpot keeps a **region**
instead, sized so the real cyclist is inside it 90% of the time, and it learns that
region from real cyclist tracks. At the same 90% coverage, a smaller region is a
better prediction.

[![CI](https://github.com/rao305/BlindSpot/actions/workflows/ci.yml/badge.svg)](https://github.com/rao305/BlindSpot/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-117%20passing-brightgreen)

<p align="center">
  <a href="https://raw.githubusercontent.com/rao305/BlindSpot/main/docs/media/crossing-results.mp4">
    <img src="docs/media/crossing-results.gif" width="360"
         alt="Simulated cyclist crossing with animated charts comparing BlindSpot and constant velocity">
  </a>
  <br>
  <sub><b><a href="https://raw.githubusercontent.com/rao305/BlindSpot/main/docs/media/crossing-results.mp4">Watch BlindSpot Crossing with charts (29 s)</a></b>:
  Animated charts compare forecast area and hard braking in simulation, then show position error across 23 recorded encounters.
  Real footage: Argoverse 2 Sensor Dataset, CC BY-NC-SA 4.0 (see <a href="#data-and-licenses">Data and licenses</a>).
  <br>Longer cut: <a href="docs/media/blindspot_x_post_v2.mp4">the 92 s demo</a> with real drives side by side, the car's point of view and the model stats.</sub>
</p>

## Results at a glance

| | Usual tracker (constant velocity) | BlindSpot |
|---|---|---|
| Area needed to hold the cyclist 90% of the time, 2 s ahead, real tracks from 3 held-out cities | 20.6 m² | **16.7 m²** (19% smaller) |
| Same, 1 s ahead | 4.0 m² | **3.2 m²** (21% smaller) |
| Same, 2 s ahead, 1,000 simulated scenes | 53.4 m² | **24.0 m²** (55% smaller) |
| Coverage actually measured (target 90%) | 0.89 to 0.92 | 0.89 to 0.92 |

Real-track rows average the three test cities in
[Real cyclist tracks](#real-cyclist-tracks-argoverse-2). Every number in this section
is printed by `python -m eval.forecast` (commands below).

## How it works

```mermaid
flowchart LR
    A[Last 2 s the cyclist was seen] --> B[Cyclist's own frame:<br/>origin at last sighting,<br/>x along direction of travel]
    B --> C[Features: position 0.5, 1, 1.5<br/>and 2 s before losing sight]
    C --> D[Ridge regression,<br/>one output per horizon:<br/>0.5, 1 and 2 s after]
    D --> E[Best guess per horizon]
    C --> F[Ellipse from training residuals,<br/>along and across travel]
    E --> G[Conformal calibration:<br/>scale until 90% of held-out<br/>cyclists fall inside]
    F --> G
    G --> H[Calibrated region<br/>drawn in the replay]
```

1. **Input.** Only what the observer saw before the cyclist disappeared: the visible
   positions, a visibility mask and the static map. Hidden truth lives in a separate
   file that predictors never read, and tests check that changing it leaves every
   prediction byte-identical.
2. **Model** (`models/learned.py`). A small ridge regression in the cyclist's own frame.
   It maps where the cyclist was over the last 2 s to where they will be 0.5, 1 and 2 s
   after losing sight, so it can learn braking, drift and turns that a straight-line
   guess can't. Each horizon gets an ellipse shaped by the training residuals. It is
   pure Python, a 9 by 9 linear system, with no ML framework.
3. **Calibration** (`eval/calibrate.py`). Split conformal prediction, one scale per
   horizon. Every predictor's region is scaled on a separate calibration set until it
   holds the true position 90% of the time, so all predictors are compared at the same
   coverage. Then the smaller region wins.
4. **Honest splits** (`tracks/splits.py`, [ADR 0003](docs/adr/0003-split-by-location.md)).
   Real data is split by whole city before any window is cut, and a check fails if a
   city or a track lands in two splits. The test city is never seen in training or
   calibration.

### The predictors compared

| Predictor | What it assumes while the cyclist is hidden | Region shape |
|---|---|---|
| **Constant velocity** | Keeps the last speed and heading (velocity fit over the last 1 s seen). This is the linear motion model used in classic multi-object trackers such as SORT[^sort]. | Circle |
| **Hold last** | The cyclist stays where they were last seen. | Circle |
| **Lane-aware** (simulation only) | Keeps the fitted speed but follows the bike lane. Needs a lane map. | Lane-shaped |
| **BlindSpot** | Learned from real tracks, in the cyclist's own frame. | Ellipse |

[^sort]: Bewley et al., *Simple Online and Realtime Tracking*, ICIP 2016
    ([arXiv:1602.00763](https://arxiv.org/abs/1602.00763)): "We approximate the
    inter-frame displacements of each object with a linear constant velocity model."
    The baseline here is that motion model, not any company's production system.

## Benchmarks

All predictors are calibrated to 90% coverage on a calibration set and scored on a
separate test set. Lower area at the same coverage is better. **Bold** is the smallest.

### Real cyclist tracks (Argoverse 2)

6,082 cyclist tracks from the Argoverse 2 motion forecasting validation split. Each
row holds out one city for testing. Region area in m², measured coverage in brackets.

| Test city | Ahead | Constant velocity | Hold last | BlindSpot | BlindSpot vs constant velocity |
|---|---|---|---|---|---|
| Washington DC | 1 s | 3.9 (0.91) | 105.5 (0.93) | **3.1** (0.91) | 21% smaller |
| Washington DC | 2 s | 20.1 (0.91) | 417.1 (0.93) | **18.3** (0.92) | 9% smaller |
| Pittsburgh | 1 s | 3.8 (0.91) | 89.9 (0.86) | **2.8** (0.91) | 26% smaller |
| Pittsburgh | 2 s | 18.8 (0.91) | 361.8 (0.86) | **14.4** (0.90) | 23% smaller |
| Miami | 1 s | 4.4 (0.91) | 106.1 (0.90) | **3.7** (0.91) | 16% smaller |
| Miami | 2 s | 22.8 (0.91) | 426.2 (0.90) | **17.4** (0.89) | 24% smaller |

```bash
pip install -e .[av2]
python -m eval.forecast --source av2 --root <av2>/motion-forecasting/val --seed 0   # 1 = Pittsburgh, 2 = Miami
```

Windows from the same track overlap, so these counts overstate how many independent
cases there are. These tracks are fully visible: they measure how well each predictor
extrapolates, not yet how it does behind a real blocker. More in
[docs/results-av2.md](docs/results-av2.md).

### Simulated scenes

1,000 test scenes from the seeded simulator (2,000 to train, 1,000 to calibrate):
cyclists hidden behind a parked van who keep going, slow down, stop or swerve.

| Ahead | Constant velocity | Hold last | Lane-aware | BlindSpot |
|---|---|---|---|---|
| 0.5 s | 0.2 (0.89) | 18.5 (0.93) | 0.2 (0.89) | **0.1** (0.92) |
| 1 s | 3.4 (0.90) | 73.5 (0.92) | 2.9 (0.90) | **1.8** (0.89) |
| 2 s | 53.4 (0.89) | 283.6 (0.91) | 36.5 (0.90) | **24.0** (0.89) |

```bash
python -m eval.forecast --source sim
```

### Demo experiments

These come from the scripts behind the demo video, which are not in this repository
yet, so treat them as reported results rather than something you can rerun here.

- **23 real moments** in the Argoverse 2 Sensor Dataset where a vehicle blocked the line
  of sight to a labeled cyclist. When the cyclist reappeared, the constant velocity guess
  was 0.33 m off (median) and up to 3.4 m off. BlindSpot's best guess was 0.24 m off
  (median), and its 90% region held the cyclist **21 of 23** times. The two drives shown
  side by side in the video were picked because the tracker missed.
- **1,300 simulated left turns** across a bike lane, in three layouts, with the same
  rule-based driving logic in every car. Only the belief about a hidden cyclist changes:

| Car's belief about a hidden cyclist | Crashes | Hard brakes | Extra time per turn* |
|---|---|---|---|
| Usual tracker: last speed for 2 s, then forget | 5 | 89 | 0.8 s |
| Constant velocity with a calibrated region | 2 | 43 | 1.5 s |
| **BlindSpot** | **2** | **28** | 1.4 s |
| Assume someone is always hiding | 0 | 21 | 1.6 s |

\*Compared with a car that can see through walls. BlindSpot's 2 remaining crashes were
cyclists the car never saw before they were hidden, so it had nothing to predict from.
The simulation uses a simple planner and scripted cyclists. It is not a road test.

## Run the replay

```bash
python -m sim.export --out web/public/scenes   # regenerate scene bundles (already committed)
cd web && npm ci && npm run dev                # open the printed local URL
```

Pick a scene and press Play. The view freezes when the cyclist is hidden and shows each
predictor's guess and calibrated region side by side. **Reveal** loads the true path.
Keys: Space plays or pauses, R reveals, arrow keys step one frame.

Four scenes are a cyclist behind a parked van. The fifth (`#sim-0b26d438`) is a car that
overtakes the cyclist and turns right across the bike lane, hiding them from a camera in
an oncoming car. The hidden cyclist brakes for the car. Constant velocity and lane-aware
send them straight on, through the car; hold-last only covers the stop with a circle
about 19 m across. BlindSpot's region covers the stop at 0.5, 1 and 2 s.

## Repository layout

```
sim/      seeded 2D simulator: road, van, camera, cyclist, line-of-sight masks
models/   constant velocity, hold last, lane-aware and the learned forecaster
tracks/   real-track readers (inD, Argoverse 2), windowing and city-held-out splits
eval/     conformal calibration, coverage and region-area metrics, the comparison runner
web/      TypeScript + Vite canvas viewer that plays exported JSON bundles
tests/    reproducibility, geometry, leakage and split checks
docs/     architecture, ADRs, data audit, results, demo plan and media
```

Python owns all physics, masks and predictions. The browser only plays them back. More
in [docs/architecture.md](docs/architecture.md) and [docs/adr](docs/adr).

## Checks

CI runs on every PR and push to main: `ruff check`, `ruff format --check`, strict `mypy`,
`pytest`, and for the viewer `tsc --noEmit` plus `vite build`. Locally:

```bash
python -m pip install pytest ruff mypy
ruff check . && ruff format --check . && mypy sim models eval tracks && python -m pytest -q
cd web && npm ci && npm run typecheck && npm run build
```

## Scope

Offline forecasting and visualization. BlindSpot controls no vehicle and makes no
road-safety claim. The driving simulation is a test bench, not evidence about any real
self-driving system.

## Data and licenses

- **Argoverse 2** © 2021 Argo AI, LLC, used under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for
  non-commercial research. No Argoverse 2 data files and no models trained on it are
  stored in this repository. The demo videos in `docs/media/` contain
  Argoverse 2 camera images and labels with our overlays, so they are shared under the
  same CC BY-NC-SA 4.0 terms (see [docs/media/NOTICE.md](docs/media/NOTICE.md)).
- **inD** access is pending. See [docs/data-audit-ind.md](docs/data-audit-ind.md).
- The license for the code in this repository is not chosen yet.
