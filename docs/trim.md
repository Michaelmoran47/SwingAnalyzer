# Trimming to the swing

A phone clip usually starts with setup and ends with waiting. Trimming hides those frames,
automatically or by hand. Code: `src/swing/trim.py`.

**Frame numbers do not change.** Frames outside the window are hidden and masked, not
renumbered, so hand labels and detected frames still refer to the original video.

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

Phases are first detected on the whole clip and that result is kept when it falls inside the
window; only otherwise is detection repeated on the window alone (with a note). The reason: the
quiet setup frames are where the takeaway rule learns the clip's noise level, and cutting them
out moved takeaway on one labelled clip from 15 to 40 frames away from the hand label.

On the three clips used so far, each automatic window contains every hand label for that clip.
That is a check on three swings, not an accuracy result.

## What it does not speed up

Pose estimation still runs on every frame of the clip, because the window is found from the
keypoints.
