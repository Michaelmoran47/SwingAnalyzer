# Streamlit demo

A local web page for looking at one swing: skeleton overlay frame by frame, detected
phases, metrics, and the hand trajectory. Code: `app/streamlit_app.py` (UI) and
`src/swing/demo.py` (analysis, unit-tested without Streamlit).

```bash
pip install -e ".[mediapipe,demo]"
streamlit run app/streamlit_app.py
```

Run it from the repo root. The page opens at `http://127.0.0.1:8501`.

On Windows, `scripts/run_demo.bat` does the same and opens the browser for you; close its
window to stop the demo. To make a desktop shortcut to it, right-click the file, choose
Show more options, then Send to, then Desktop (create shortcut).

## What the page does

Upload a swing in the sidebar, choose the camera view and press **Analyse swing**. MediaPipe runs
on this machine (about 15 frames per second on a laptop CPU, so a couple of minutes for a 240 fps
clip). The page then shows:

- the **address, top, impact and finish** frames with the skeleton drawn on them;
- **Timing**: backswing, downswing, tempo;
- **Angles and positions** that this camera view can measure (spine angle at address, top and
  impact; hips toward the ball from down-the-line; hip slide, head sway and turn proxies from
  face-on), with the ones it cannot measure named below;
- collapsed sections for details: *Frame by frame*, *Phase details*, *All measurements*,
  *Hand trajectory* and *Saved swings*.

Every analysed swing is **saved automatically** to the swing library in `outputs/swings/`
(measurements and keypoints, not the video); see [library.md](library.md).

Everything else (capture frame rate, trimming, smoothing, keypoint confidence, the ball and shaft
cues) sits under **Advanced settings** in the sidebar with working defaults.

**A clip on this machine** (the other choice under *Source*) lists videos in `data/raw/` that
already have keypoints in `outputs/` (made with `swing overlay <clip> --keypoints
outputs/<clip>.npz`, any backend). Hand labels from `data/labels/<clip>.json` are used if
present, which is how the detectors are checked. Keypoint files are matched by name:
`<clip>.npz` or `<clip>_<anything>.npz`; smoothed and partial files are skipped with the reason.

Decoded frames of local clips are cached in `outputs/.frame_cache/` (safe to delete). Uploads
live in a temporary folder for the session only.

## Trimming

The sidebar crops the clip to the swing (automatic, manual or off) before analysis, and the cropped clip's frames start at 0: see [trim.md](trim.md).

## Frame rate

Any frame rate from 15 fps up works; the page shows what one frame is in milliseconds at low
rates (phase times are only good to about one frame). If the detected timings cannot belong to a
real-time swing, the page shows **"The phase timings look wrong"** and withholds tempo and the
other time-based metrics. That usually means the clip was slowed down (see
[capture_protocol.md](capture_protocol.md#any-video-and-clips-that-lose-their-real-timeline)).

For any clip stamped below 100 fps the page adds a panel, **Was this clip slowed down? What
changes if it was**. It re-runs the analysis as if the file had been slowed by 1x, 2x, 4x, 8x and
16x and shows, per assumption, whether the timings could be a real swing, the top, impact and
finish frames, the durations and the tempo ratio. On the two slowed clips tried so far the frames
barely moved between 2x and 8x while the seconds scaled directly; the finish moved most, and the
16x row broke detection on one clip yet still passed the plausibility ranges, so read the frame
columns, not only the yes/no. It cannot say which row is true.

The sidebar **Capture frame rate** control (default: the rate stamped in the file) lets you say
the clip was recorded at 240 or 120 fps and re-timed to play slowly. The page then says all
timings assume that rate and that this is your claim. The chosen rate is also used for the times
in *Frame by frame* and the plot. Below 15 fps nothing is computed.

## Impact from the ball

The sidebar option **Find impact from the ball** (on by default) looks in the video for the
ball on the tee and takes impact as the first frame it leaves; see [impact_cue.md](impact_cue.md).
*Phase details* says which source was used. If no ball is found, impact stays hand-based and the
reason is shown. The first time costs tens of seconds (it decodes the clip up to impact); the
answer is remembered in `outputs/.cue_cache/`. Switch it off to skip reading the video.

## What the page says about trust

The page says under its title that these are 2D measurements checked on a few swings, not a
coaching verdict. *Phase details* and *All measurements* say how each value was found. Metrics that cannot be measured
from the chosen camera view are listed as unavailable with the reason. You choose the
view (down-the-line or face-on); the app does not guess it.

## Privacy and configuration

- `.streamlit/config.toml` makes the server listen on `127.0.0.1` only and turns off
  usage statistics. Streamlit's default is to listen on every network interface, which
  would serve your swing frames to anyone on the network. Do not change this without a
  reason.
- Nothing is uploaded anywhere. Folders can be changed with `SWING_RAW_DIR`,
  `SWING_OUT_DIR`, `SWING_LABELS_DIR`, `SWING_LIBRARY_DIR` and `SWING_CACHE_DIR`.
- The raw video and keypoints are gitignored, so there is no public hosted demo.
  Publishing one needs a clip you are happy to share.

## Dependency note

Streamlit is pinned to 1.40.2 and protobuf to below 5. Newer Streamlit releases need
protobuf 5.26 or later, and MediaPipe 0.10.21 needs protobuf below 5; installing the
newest Streamlit alongside MediaPipe makes MediaPipe fail with
`'FieldDescriptor' object has no attribute 'label'`. The pins keep both working
(`pip check` is clean).

## Tests

`tests/test_demo.py` covers the analysis layer and runs the real app headlessly (Streamlit's
`AppTest`) against a synthetic clip: it renders the summary cards, lists the right phase frames,
switches measurements with the camera view, saves to the library, skips stale keypoint files, and
shows guidance when no clip exists. An analysed upload is tested by setting session state
directly, since the test harness cannot upload a file; the upload widget and the live MediaPipe
run inside the page are not covered by a test.
