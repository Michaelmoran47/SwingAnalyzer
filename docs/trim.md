# Trimming to the swing

A phone clip usually starts with setup and ends with waiting. Trimming hides those frames,
automatically or by hand. Code: `src/swing/trim.py`.

**Cropping comes first, and the cropped clip starts at frame 0.** Everything after the crop
(smoothing, phase detection, metrics, the ball and shaft cues, the frame slider, the plots) works on
the cropped clip as if it were the whole video. The page says which original frame is its frame 0.
Hand labels from the label tool are in original frame numbers; the page shifts them to match and
drops any outside the window. The window you set or save is in original frame numbers.

## In the demo

Sidebar, **Trim to the swing**:

- **Auto** (default): finds the swing. If it cannot, the whole clip is shown and it says so.
- **Manual**: set the first and end frame with a slider. **Save this trim** (saved clips only)
  remembers it in `outputs/trims/`, and the label tool then opens at that frame.
- **Whole clip**: no trimming.

**Save a cropped copy of the video** writes `outputs/<clip>_swing.mp4`. It is re-encoded; the
original is not touched.

## From the command line

```bash
swing trim outputs/IMG_6004.npz                                   # show the window found
swing trim outputs/IMG_6004.npz --video data/raw/IMG_6004.MOV --save
swing trim outputs/IMG_6004.npz --video data/raw/IMG_6004.MOV -o outputs/IMG_6004_swing.mp4
swing trim outputs/IMG_6004.npz --video data/raw/IMG_6004.MOV --start 600 --end 1200 --save
```

`--end` is exclusive.

## How the swing is found

In a full swing the hands go above the shoulders twice (top of the backswing and
follow-through) with a short dip through impact between. Setup and waggles do not do that.
With several such patterns (a practice swing, a looping video) the one with the quickest
downswing is taken and the page asks you to check it. The window is padded before the takeaway
and after the follow-through, in proportion to the swing's length.

**It does not find** half swings, chips or putts, or a clip that stops before the
follow-through. Set those by hand.

## Effect on detection

The quiet setup frames are where the takeaway rule learns a clip's noise level, so cutting them
changes takeaway (the margin kept before the swing is a share of the swing's length). Measured
on the labelled clips, with errors against the hand label (frames; negative = early):

| clip | takeaway, whole clip | takeaway, cropped first |
|---|---|---|
| IMG_6004 | -16 | +8 |
| IMG_6003 (240 fps) | +15 | +40 |
| screen recording | -35 | -35 |

Top, impact and finish came out identical on all three (`python scripts/trim_effect.py`).
Three swings, one annotator: this is a measurement, not a tuned result.

## What it does not speed up

Pose estimation still runs on every frame of the clip, because the window is found from the
keypoints.
