# Swing library

The demo saves every swing it analyses to `outputs/swings/` (change with `SWING_LIBRARY_DIR`),
without a button. Code: `src/swing/library.py`. It stays on this machine and is gitignored
with the rest of `outputs/`.

```
outputs/swings/<video name>-<first 10 hex of the video's SHA-256>/
  swing.json      what was measured, and how
  keypoints.npz   raw keypoints of the analysed (cropped) clip
```

The video is not copied. The folder name comes from the video's content, so analysing the same
video again (even renamed, or uploaded twice) replaces its record; the last settings win. The
record is only rewritten when something in it changed.

## swing.json (schema version 1)

| field | what |
|---|---|
| `id`, `saved_at` | folder name; UTC time of the last write |
| `golfer.handedness` | `right` (assumed by the whole analysis) |
| `view` | `dtl` (down-the-line) or `fo` (face-on), as chosen on the page |
| `source` | video name, SHA-256, frame count, frame rate used, the file's own rate if you overrode it, pose backend, crop window in the video's frame numbers |
| `plausible`, `warnings` | whether the timings look like a real-time swing, and the detector's notes |
| `phases` | for each phase found: frame (in the cropped clip), time in seconds, where it came from |
| `timing` | `backswing_s`, `downswing_s`, `tempo_ratio` (`null` when not measurable) |
| `measurements` | every other metric with its value and unit (`null` when not measurable) |
| `unavailable` | metric -> why it was not measured |
| `poses` | for each phase found: 17 COCO keypoints as `[x, y, confidence]`, origin at the hip midpoint at address, units of torso length at address, image axes (y down) |

Definitions of the metrics: [metrics.md](metrics.md). All values are 2D, from one camera view.

## Why it is laid out this way

The next goal is to compare a swing with reference swings (for example professionals). The
record keeps what such a comparison needs without the video: timing in seconds, angles, and
poses at matching phases in a frame that does not depend on camera distance or resolution.
`keypoints.npz` keeps the whole motion, so a comparison over time (not just at the key phases),
or better detection rules, can be run later on old swings.

Comparisons only make sense between swings filmed from the same view; the record stores the
view so they can be matched. No reference swings are included: there is no licensed source yet
(see [golfdb.md](golfdb.md)).
