# Media notice

`blindspot_x_post_v2.mp4` (the 92 s demo) and `blindspot_preview.gif` (a 9 s excerpt)
show replays of recorded drives from the **Argoverse 2 Sensor Dataset**, © 2021 Argo AI,
LLC: camera images, lidar points and human-labeled boxes, with BlindSpot's overlays
drawn on top. The driving-simulation part of the video is our own simulator.

Because they adapt Argoverse 2 material, these two files are shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): credit Argoverse 2
and BlindSpot, non-commercial use only, and share adaptations under the same terms.
Faces and license plates are blurred in the source dataset.

What the overlays mean:

- **Usual tracker** keeps a hidden cyclist moving at their last speed and heading.
- **BlindSpot** draws a region sized to hold the real cyclist 9 times in 10.
- **Close-call risk** is the chance the cyclist crosses the car's path within 1.5 s of
  the car over the next 4 s, from each method's own prediction. It is not a crash
  probability. The tiers (5%, 20%, 50%) are our own thresholds.
- These are replays: the car drove as recorded, and no planner reacted to the numbers.
- The drives were picked to show the difference, and the video says so.

This notice covers these two media files only. It does not set a license for the code.
