# Demo footage plan

These clips frame the demo. None of them is scored: none gives a hidden
ground-truth path, so every number in the project comes from simulation or real
tracks with known positions.

## Clips

| Role | Clip | What it shows | Caveat |
| --- | --- | --- | --- |
| Real-world reference (opening) | [Waymo ride-along at 17:03](https://www.youtube.com/watch?v=Y6GxDr0L-64&t=1023s) | Santa Monica road footage. The uploader marks this chapter as the car yielding to a cyclist who was blocked from view. | I've confirmed the chapter, not whether the camera gives a clear track of the cyclist before they disappear. |
| Contrast case | [Dashcam: cyclist appears from behind a truck](https://www.reddit.com/r/Dashcam/comments/1i3u69p/insignia_nsdcdchh2_they_didnt_stop/), from about 0:12 | The thread points out a brief view of the bike tires under the truck before the rider emerges. | If we can't establish a usable earlier track, the model shouldn't pretend it has one. |
| Sequence to recreate | [Research preprint, Figure 1](https://easychair.org/publications/preprint/J3tf/open#page=4) | Cyclist visible beside a car, hidden as the car turns, then visible again. | A figure, not a video. It's the closest match to what the model tests. |
| Staged test footage | [Euro NCAP test video](https://www.youtube.com/watch?v=5RZl3vU7UAM) and the [matching assessment](https://www.euroncap.com/assessments/im/im5/1153/) | The assessment lists a cyclist crossing from behind parked vehicles. | Controlled test footage, not a road encounter. |

## The cut

1. Link the Waymo moment as the real-world reference.
2. Cut to our own replay of the Figure 1 setup.
3. Freeze on the last visible frame and show the tracker line and the model's prediction region.
4. Reveal where the cyclist actually reappears.

## Limits

- The X upload uses our own footage or simulation, unless we have permission to reuse someone else's clip.
- None of these links gives the hidden ground-truth path needed to score the model, so they stay illustrations.
- Staged footage of our own uses consenting participants, stationary cameras and a stationary blocker, with no moving motor vehicle.
