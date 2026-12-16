# 2. Truth lives in its own file and scene ids are hashes

Status: accepted

## Context

The point of the project is predicting a hidden path. Any route by which the hidden
path or the maneuver label reaches a predictor makes the result meaningless. An early
draft put the maneuver name in the scene id, which reached the predictor input.

## Decision

- Each scene has three files: `observed.json`, `predictions.json` and `truth.json`.
  Only `truth.json` holds the full path and the maneuver.
- Scene ids are `sim-` plus 8 hex characters of a SHA-256 over the seed and maneuver.
- The predictor input holds no id or other metadata, and refuses a bundle that carries
  truth.
- The scene index is sorted by id and has no titles.

## Consequences

- Leakage tests can perturb truth and compare the other two files byte for byte.
- The viewer fetches `truth.json` only on Reveal.
