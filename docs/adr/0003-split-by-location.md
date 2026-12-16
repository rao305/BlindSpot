# 3. Split real data by location before windowing

Status: accepted

## Context

Real tracks come from a handful of intersections. Windows cut from the same track, or
from the same intersection, share geometry and traffic patterns. Random window splits
would let a model memorize an intersection and look better than it is.

## Decision

Assign whole locations to train, calibration and test before cutting any windows. With
inD's four locations: two for training, one for calibrating region sizes, and one held
out and frozen for the final test.

## Consequences

- Fewer training windows than a random split.
- Reported coverage reflects an unseen intersection, which is the claim we want to make.
