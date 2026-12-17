# Learned forecaster on Argoverse 2

First comparison on real cyclist tracks, December 2026.

**Data.** The Argoverse 2 motion forecasting validation split, 24,988 scenarios, read
with `tracks/av2.py`. 6,082 cyclist tracks are long enough for one window of 1 s
history and 2 s future. Windows are 2 s of history and 4 s of future, one per second.
The test city is held out from both training and calibration.

**Method.** `python -m eval.forecast --source av2 --root <val folder> --seed S`. Every
predictor is calibrated to 90% coverage on the calibration city and scored on the
test city. Smaller regions at the same coverage are better.

| Test city (seed) | Horizon | Constant velocity | Learned | Smaller by |
|---|---|---|---|---|
| Washington DC (0) | 1 s | 3.9 m², 0.91 | 3.1 m², 0.91 | 21% |
| Washington DC (0) | 2 s | 20.1 m², 0.91 | 18.3 m², 0.92 | 9% |
| Pittsburgh (1) | 1 s | 3.8 m², 0.91 | 2.8 m², 0.91 | 26% |
| Pittsburgh (1) | 2 s | 18.8 m², 0.91 | 14.4 m², 0.90 | 23% |
| Miami (2) | 1 s | 4.4 m², 0.91 | 3.7 m², 0.91 | 16% |
| Miami (2) | 2 s | 22.8 m², 0.91 | 17.4 m², 0.89 | 24% |

Each cell is mean region area and coverage on the test city. Hold-last needs regions
about 20 times larger than either.

**Caveats.** Windows from the same track overlap, so the counts overstate how many
independent cases there are. These tracks are fully visible: they show how well each
predictor extrapolates, not yet how it does behind a real occluder.

**Attribution.** Argoverse 2 © 2021 Argo AI, LLC, used under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for
non-commercial research. No Argoverse data files are stored in this repository. The demo media in
`docs/media/` adapt its imagery under the same license (see `media/NOTICE.md`).
