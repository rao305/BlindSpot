# 1. Python is the source of truth; the viewer reads static bundles

Status: accepted

## Context

The replay needs the same scene, mask and prediction every time, and the same numbers
must feed evaluation. Computing any of this in the browser would give two
implementations that can drift.

## Decision

All scene generation, occlusion and prediction happen in Python. The output is static
JSON under `web/public/scenes/`. The viewer only draws and animates.

## Consequences

- Tests in Python cover everything the viewer shows.
- The viewer can be hosted as static files with no backend.
- Changing a scene means re-running the export and committing the bundles; a test
  checks the committed bundles match a fresh export.
