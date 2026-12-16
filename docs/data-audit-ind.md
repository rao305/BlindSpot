# Data audit: inD (cyclist trajectories)

Source: the official inD page (levelxdata.com/ind-dataset) and its format guide
(inD-Format 1.1 PDF), read 2026-12-16.

## What the public pages say

- Drone-recorded road user trajectories at four German intersections.
- Totals on the page: about 8,200 vehicles and about 5,300 vulnerable road users
  (pedestrians, bicyclists and motorcycles grouped together).
- No public count of bicyclists, overall or per location. That has to come from the
  data itself.
- Per recording: `XX_recordingMeta.csv` (frameRate, numTracks, numVehicles, numVrus,
  orthoPxToMeter), `XX_tracksMeta.csv` (class, initialFrame, finalFrame, numFrames),
  `XX_tracks.csv` (xCenter and yCenter in meters in a local frame, frame,
  trackLifetime, velocity, acceleration, heading) and `XX_background.png`
  (georeferenced aerial image).
- Parsing and plotting scripts: github.com/ika-rwth-aachen/drone-dataset-tools.

## Access (non-commercial)

- Free for non-commercial research, teaching or publications.
- Request through the form on the official page. Each request is reviewed by hand
  and they may ask follow-up questions.
- The form asks for full name, an official university or company address,
  affiliation, project type (thesis, dissertation, paper, public project, other),
  and a description of you, your project and how you will use the data.
- The terms: use only for the stated application, do not pass the data on, cite
  the dataset, no commercial use. Commercial use needs a separate agreement.

## Audit to run once access arrives

1. Open one recording, filter `tracksMeta` by the bicycle class, plot five complete
   tracks in meters over the background image (scale with `orthoPxToMeter`).
2. Resample by timestamp (not frame index) to 10 Hz.
3. Count eligible tracks per location: at least 1 s of history plus 2 s of future.
4. Pilot bar: 100 eligible cyclist tracks across at least three locations, with a
   held-out location of at least 25. Report actual counts.
5. Split by location before windowing: two for training, one for calibration, one
   frozen for the final test.

## Running the count

`tracks/ind.py` reads the three CSV files of every recording in a folder, keeps the
`bicycle` class, resamples by timestamp to 10 Hz and counts eligible tracks per
location against the pilot bar:

```bash
python -m tracks.ind --root /path/to/inD/data
```

It was written against the format guide and tested on a small made-up recording in
the same layout, not on real inD files yet. Check the column names and the class
label on the first real recording.

## Fallback

Argoverse 2 Motion Forecasting has a cyclist category and official tooling. Sample
a small subset first and check cyclist labels and track completeness before scaling.
Its motion tracks and its sensor camera clips are separate products and should not
be assumed to pair.
