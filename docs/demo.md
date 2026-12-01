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

## Two ways in

- **Saved analysis.** Lists videos in `data/raw/` and, for each, the keypoint files in
  `outputs/` whose name starts with the clip name (made with
  `swing overlay <clip> --keypoints outputs/<clip>.npz`, any backend). Only raw keypoints
  covering the whole clip are offered; already-smoothed and partial files are skipped
  with the reason shown. Hand labels from `data/labels/<clip>.json` are used if present.
- **Upload a video.** Runs MediaPipe on the uploaded file, on this machine (about 15
  frames per second on a laptop CPU; a 240 fps clip takes a couple of minutes). RTMPose
  is not offered here: use the CLI, then pick the saved analysis. By default nothing is
  kept: the video sits in a temporary folder and the keypoints live in the page session,
  so they are lost when you restart the server.
  - **Keep this analysis.** After an upload is analysed, the sidebar offers a name and a
    **Save clip and keypoints** button. It copies the video to `data/raw/` and the raw
    keypoints to `outputs/` (and stores the decoded frames in the cache, so no second
    decode), after which the clip appears under *Saved analysis* and opens quickly.
    Nothing is saved unless you press it. It never overwrites: if the name is taken
    (any video extension, or an existing keypoint file) it says so and writes nothing.
    The name is reduced to letters, digits, dot, dash and underscore.

Keypoint files are matched to videos by name: `<clip>.npz` or `<clip>_<anything>.npz`.
When one name is a prefix of another (`swing` and `swing_2`), each file goes to the clip
with the longest matching name.

The first view of a clip decodes every frame once and saves the shrunken frames to
`outputs/.frame_cache/` (measured on `IMG_6004`, 1551 frames of 1080x1920: 46.5 s the
first time, 0.2 s from the cache, 70 MB on disk). After that, launches open in a few
seconds (reading the video's frame timestamps still takes a moment). The cache is keyed
on the file's path, size and modification time, so replacing the video rebuilds it; a
damaged cache file is rebuilt automatically. It is safe to delete the folder at any time.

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
on the Frames tab and the plot. Below 15 fps nothing is computed.

## Impact from the ball

The sidebar option **Find impact from the ball** (on by default) looks in the video for the
ball on the tee and takes impact as the first frame it leaves; see [impact_cue.md](impact_cue.md).
The Phases tab says which source was used. If no ball is found, impact stays hand-based and the
reason is shown. The first time costs tens of seconds (it decodes the clip up to impact); the
answer is remembered in `outputs/.cue_cache/`. Switch it off to skip reading the video.

## What the page says about trust

The banner and tables repeat what the docs say: one swing, 2D geometry, only top and
impact compared with hand labels, address and finish threshold-defined, metrics with
no reference measurement, confidence not an error flag. Metrics that cannot be measured
from the chosen camera view are listed as unavailable with the reason. You choose the
view (down-the-line or face-on); the app does not guess it.

## Privacy and configuration

- `.streamlit/config.toml` makes the server listen on `127.0.0.1` only and turns off
  usage statistics. Streamlit's default is to listen on every network interface, which
  would serve your swing frames to anyone on the network. Do not change this without a
  reason.
- Nothing is uploaded anywhere. Folders can be changed with `SWING_RAW_DIR`,
  `SWING_OUT_DIR`, `SWING_LABELS_DIR` and `SWING_CACHE_DIR`.
- The raw video and keypoints are gitignored, so there is no public hosted demo.
  Publishing one needs a clip you are happy to share.

## Dependency note

Streamlit is pinned to 1.40.2 and protobuf to below 5. Newer Streamlit releases need
protobuf 5.26 or later, and MediaPipe 0.10.21 needs protobuf below 5; installing the
newest Streamlit alongside MediaPipe makes MediaPipe fail with
`'FieldDescriptor' object has no attribute 'label'`. The pins keep both working
(`pip check` is clean).

## Tests

`tests/test_demo.py` covers the analysis layer and runs the real app headlessly
(Streamlit's `AppTest`) against a synthetic clip: it renders, shows the caution banner,
lists the right phase frames, switches metrics with the camera view, skips stale keypoint
files, and shows guidance when no clip exists. Saving an upload is tested end to end (session state is
set directly, since the test harness cannot upload a file). The upload widget and the live
MediaPipe run inside the page are not covered by a test. Checked by hand in a browser on `IMG_6004`: frame
jump, overlay, and all tabs.
