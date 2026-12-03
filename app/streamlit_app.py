"""Swing Analyzer.  Run from the repo root:  streamlit run app/streamlit_app.py

Upload a swing; the page reads its timing, angles and positions, shows a summary, and saves the
numbers to a local swing library (outputs/swings/) without being asked. Everything runs on this
machine; nothing is sent anywhere. Folders can be changed with SWING_RAW_DIR, SWING_OUT_DIR,
SWING_LABELS_DIR and SWING_LIBRARY_DIR.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from swing.demo import (DISPLAY_NAMES, METRIC_INFO, analyze, apply_ball_cue, apply_shaft_cue, ball_cue_cached,
                        find_clips, format_value, hand_figure, metric_table, overlay_rgb, phase_table,
                        shaft_cue_cached, slowdown_scan, usable_keypoint_files)
from swing.io import cached_jpeg_frames, load_jpeg_frames, probe_video
from swing.labels import PHASES, PhaseLabels
from swing.library import build_record, library_table, load_swings, save_swing, video_digest
from swing.phases import PhaseParams
from swing.pose import J, PoseSequence
from swing.smoothing import smooth_sequence
from swing.trim import crop_labels, crop_sequence, export_clip, find_swing_window, load_trim, save_trim

RAW = os.environ.get("SWING_RAW_DIR", "data/raw")
OUT = os.environ.get("SWING_OUT_DIR", "outputs")
LABELS = os.environ.get("SWING_LABELS_DIR", "data/labels")
LIBRARY = os.environ.get("SWING_LIBRARY_DIR", str(Path(OUT) / "swings"))
IMG_HEIGHT = 720
# Decoded frames are saved here (safe to delete); the first view of a clip fills it.
CACHE = os.environ.get("SWING_CACHE_DIR", str(Path(OUT) / ".frame_cache"))
CUE_CACHE = os.environ.get("SWING_CUE_CACHE_DIR", str(Path(OUT) / ".cue_cache"))
TRIMS = os.environ.get("SWING_TRIMS_DIR", str(Path(OUT) / "trims"))
UPLOAD, LOCAL = "Upload a swing", "A clip on this machine"
KEY_PHASES = ("address", "top", "impact", "finish")
TIMING = ("backswing_s", "downswing_s", "tempo_ratio")

st.set_page_config(page_title="Swing Analyzer", layout="wide")


@st.cache_data(show_spinner="Reading video timestamps...")
def cached_probe(path: str, mtime: float):
    return probe_video(path)


@st.cache_resource(show_spinner="Loading frames (a clip's first time takes a minute or two; later it is quick)...")
def cached_frames(path: str, mtime: float, scale: float, persist: bool):
    if persist:  # clips kept on disk: also save the frames for the next launch
        return cached_jpeg_frames(path, scale, CACHE)[0]
    return load_jpeg_frames(path, scale)  # uploads live in a temp folder: no disk cache


@st.cache_data
def cached_sequence(path: str, mtime: float):
    return PoseSequence.load(path)


@st.cache_data(show_spinner=False)
def cached_digest(path: str, mtime: float) -> str:
    return video_digest(path)


def _mtime(p) -> float:
    return Path(p).stat().st_mtime


def pick_local():
    clips = find_clips(RAW, OUT, LABELS)
    if not clips:
        st.info(f"No videos found in `{RAW}`. Upload a swing instead, or analyse a clip there with "
                "`swing overlay <clip> --keypoints outputs/<clip>.npz`.")
        return None
    clip = st.sidebar.selectbox("Clip", clips, format_func=lambda c: c.video.name)
    info = cached_probe(str(clip.video), _mtime(clip.video))
    usable, skipped = usable_keypoint_files(clip.keypoints, info.frame_count)
    if not usable:
        st.info("No full-clip keypoint file for this clip yet. Create one with "
                f"`swing overlay {clip.video} --keypoints {OUT}/{clip.video.stem}.npz`.")
        for p, why in skipped:
            st.caption(f"skipped `{p.name}`: {why}")
        return None
    kp = st.sidebar.selectbox("Pose backend / keypoints", usable,
                              format_func=lambda k: f"{k.backend}  ({k.path.name})")
    for p, why in skipped:
        st.sidebar.caption(f"skipped `{p.name}`: {why}")
    labels = PhaseLabels.load(clip.labels) if clip.labels else None
    return dict(video=clip.video, info=info, seq=cached_sequence(str(kp.path), _mtime(kp.path)),
                backend=kp.backend, source=kp.path.name, labels=labels, local=True)


def pick_upload():
    up = st.sidebar.file_uploader("Swing video (iPhone slo-mo works best)", type=["mov", "mp4", "m4v"])
    state = st.session_state.get("upload")
    if up is not None and st.sidebar.button("Analyse swing", type="primary"):
        if state:
            shutil.rmtree(state["dir"], ignore_errors=True)
        d = tempfile.mkdtemp(prefix="swing_upload_")
        path = Path(d) / up.name
        path.write_bytes(up.getbuffer())
        try:
            info = probe_video(path)
            from swing.pose import estimate_video, get_estimator

            bar = st.progress(0.0, text="Finding the body in each frame...")
            with get_estimator("mediapipe") as est:
                seq = estimate_video(path, est, progress=lambda i, n: bar.progress(i / n, text=f"frame {i} of {n}"))
            bar.empty()
            state = dict(dir=d, video=path, info=info, seq=seq, backend="mediapipe",
                         source=f"uploaded: {up.name}", labels=None, local=False)
            st.session_state["upload"] = state
        except Exception as e:
            shutil.rmtree(d, ignore_errors=True)
            st.error(f"Could not analyse that video: {e}")
            return None
    if not state:
        st.info("Upload a swing video in the sidebar and press **Analyse swing**. It is processed on this "
                "machine (a couple of minutes for a slow-motion clip on a laptop).")
        return None
    return state


def card(col, name: str, value) -> None:
    note = METRIC_INFO.get(name, ("", ""))[1]
    col.metric(DISPLAY_NAMES.get(name, name), format_value(name, value), help=note or None)


# ---------------------------------------------------------------- sidebar

st.title("Swing Analyzer")
st.caption("2D measurements from pose keypoints on one camera view. Checked on a few swings only: "
           "measurements, not a coaching verdict. Right-handed golfer assumed.")

mode = st.sidebar.radio("Source", [UPLOAD, LOCAL])
view = st.sidebar.radio("Camera view of this clip", ["dtl", "fo"],
                        format_func=lambda v: {"dtl": "Down-the-line", "fo": "Face-on"}[v],
                        help="Decides which measurements are possible.")
data = pick_upload() if mode == UPLOAD else pick_local()
if data is None:
    st.stop()
info, seq = data["info"], data["seq"]

with st.sidebar.expander("Advanced settings"):
    stamped = float(seq.fps)
    FPS_CHOICES = {"stamped": f"As stamped in the file ({stamped:.1f} fps)"}
    for n_fps in (60, 120, 240, 480, 960):  # real capture rates the file could have been slowed from
        if n_fps > stamped * 1.2:
            FPS_CHOICES[str(n_fps)] = f"{n_fps} fps capture (file slowed {n_fps / stamped:.1f}x)"
    fps_choice = st.selectbox(
        "Capture frame rate", list(FPS_CHOICES), format_func=FPS_CHOICES.get, key=f"fps_{data['source']}",
        help="Timing needs the real capture rate. Leave this on the file's rate unless the file was "
             "re-timed (a swing that takes seconds instead of about a second).")
    capture_fps = None if fps_choice == "stamped" else float(fps_choice)
    window_s = st.slider("Smoothing window (s)", 0.02, 0.15, 0.06, 0.01,
                         help="Savitzky-Golay, zero-phase. Default 0.06.")
    min_conf = st.slider("Minimum keypoint confidence", 0.0, 0.9, 0.3, 0.05,
                         help="Below this a joint counts as missing.")
    use_ball = st.checkbox(
        "Find impact from the ball", True,
        help="Takes impact as the first frame the ball leaves the tee. Needs a visible ball and a fairly "
             "steady camera; otherwise impact comes from the hands.")
    use_shaft = st.checkbox("Estimate shaft-parallel (experimental)", False,
                            help="Finds the club shaft in the backswing. Unvalidated; off by default.")

    # ---- crop to the swing first; the cropped clip's frames start at 0
    n_frames = len(seq)
    saved_trim = load_trim(data["video"], TRIMS) if data["local"] else None
    auto = find_swing_window(smooth_sequence(replace(seq, fps=capture_fps or seq.fps), min_conf, window_s=window_s))
    trim_mode = st.radio(
        "Trim to the swing", ["Auto", "Manual", "Whole clip"], index=1 if saved_trim else 0,
        key=f"trim_mode_{data['source']}",
        help="Auto finds the swing from the hands going above the shoulders, dipping through impact and "
             "going up again. Manual: set the frames yourself.")
    trim = None
    if trim_mode == "Auto":
        if auto:
            trim = (auto.start, auto.end)
            st.caption(auto.note)
        else:
            st.caption("No swing found automatically (half swings and chips are not detected). "
                       "Choose Manual to set the frames.")
    elif trim_mode == "Manual":
        initial = saved_trim or ((auto.start, auto.end) if auto else (0, n_frames))
        initial = (min(initial[0], n_frames - 2), min(initial[1], n_frames))
        # Seeded once, then re-assigned each run: a change of smoothing or mode must not discard your window.
        trim_key = f"trim_{data['source']}"
        st.session_state[trim_key] = st.session_state.get(trim_key, st.session_state.get("_" + trim_key, initial))
        lo_m, hi_m = st.slider("Original frames to keep (start, end)", 0, n_frames, key=trim_key)
        st.session_state["_" + trim_key] = (lo_m, hi_m)
        if hi_m - lo_m >= 2:
            trim = (lo_m, hi_m)
            if data["local"] and st.button("Save this trim",
                                           help="Remembered for this clip; the label tool opens here too."):
                save_trim(data["video"], lo_m, hi_m, TRIMS)
                st.success("Saved.")
        else:
            st.caption("The window must hold at least 2 frames.")
    lo, hi = trim if trim else (0, n_frames)
    if trim and st.button("Save a cropped copy of the video",
                          help="Writes a re-encoded mp4 of just these frames. The original is not touched."):
        target = Path(OUT) / f"{Path(data['video']).stem}_swing.mp4"
        with st.spinner("Writing the cropped copy..."):
            export_clip(data["video"], target, lo, hi, info.fps)
        st.success(f"Written to `{target}`.")

# ---------------------------------------------------------------- analysis

seq_full = seq
if trim:  # cropping comes first: from here on, frame 0 is frame `lo` of the video
    seq = crop_sequence(seq, lo, hi)
    if data["labels"] is not None:
        data = {**data, "labels": crop_labels(data["labels"], lo, hi)}
a = analyze(seq, view, window_s, min_conf, data["labels"], capture_fps, crop_start=lo)
fps_used = a.smooth.fps
_four = [a.phases.frames.get(p) for p in ("address", "takeaway", "top", "impact")]
if use_ball and None not in _four and all(x < y for x, y in zip(_four, _four[1:])):
    with st.spinner("Looking for the ball in the video (first time only)..."):
        a = apply_ball_cue(a, ball_cue_cached(data["video"], a, CUE_CACHE, lo))
if use_shaft and a.phases.frames.get("takeaway") is not None and a.phases.frames.get("top") is not None:
    with st.spinner("Looking for the club shaft in the backswing (experimental; first time only)..."):
        a = apply_shaft_cue(a, shaft_cue_cached(data["video"], a, CUE_CACHE, lo))

# ---- save to the swing library in the background (rewritten only when something changed)
saved_to, save_error = None, None
try:
    record = build_record(a, video_name=Path(data["video"]).name,
                          digest=cached_digest(str(data["video"]), _mtime(data["video"])),
                          backend=data["backend"], frame_count=info.frame_count, crop=trim)
    saved_to, _ = save_swing(record, a.raw, LIBRARY)
except Exception as e:  # never let saving break the page
    save_error = str(e)

# ---------------------------------------------------------------- problems first

MIN_FPS = PhaseParams().min_fps
if fps_used < MIN_FPS:
    st.error(f"This clip's timeline is {fps_used:.1f} fps, below the {MIN_FPS:.0f} fps the phase rules "
             "have been checked down to, so phases and measurements are **not computed**. " + a.phases.warnings[0])
elif not a.phases.plausible:
    st.warning("**The phase timings look wrong.** " + a.phases.warnings[-1])
if capture_fps is not None:
    st.info(f"Timings assume this clip was captured at {capture_fps:.0f} fps; the file says "
            f"{stamped:.1f}. If that is not true for this clip, every time here is wrong.")
if capture_fps is None and stamped < 100:
    with st.expander("Was this clip slowed down? What changes if it was", expanded=not a.phases.plausible):
        st.markdown(
            "A re-timed slow-motion file only stores its playback rate, so **how much it was slowed is "
            "unknown**. Each row re-runs the analysis as if the clip had been slowed by that factor; rows "
            "marked *no* cannot be a real-time swing. Pick the rate your camera recorded at under "
            "**Advanced settings → Capture frame rate**.")
        st.dataframe(slowdown_scan(seq, view, window_s, min_conf), hide_index=True, use_container_width=True)

scale = min(1.0, IMG_HEIGHT / info.height)
jpegs = cached_frames(str(data["video"]), _mtime(data["video"]), scale, data["local"])[lo:hi]

st.caption(f"{data['source']} | {info.width}x{info.height}, {fps_used:.1f} fps"
           f"{' (set by you)' if a.stamped_fps else ''} | view: **{'down-the-line' if view == 'dtl' else 'face-on'}**"
           + (f" | cropped to the swing: {hi - lo} of {n_frames} frames, frame 0 = video frame {lo}" if trim else ""))

# ---------------------------------------------------------------- summary

frames = a.phases.frames
for col, p in zip(st.columns(len(KEY_PHASES)), KEY_PHASES):
    f = frames.get(p)
    with col:
        if f is None or f >= len(jpegs):
            st.markdown(f"**{p.capitalize()}**")
            st.caption("not found")
            continue
        filled = a.smooth.filled[f] if a.smooth.filled is not None else None
        st.image(overlay_rgb(jpegs[f], a.smooth.keypoints[f], scale, filled, min_conf), use_container_width=True)
        st.markdown(f"**{p.capitalize()}** · {f / fps_used:.2f} s")

values = a.metrics.values
st.subheader("Timing")
for col, name in zip(st.columns(3), TIMING):
    card(col, name, values.get(name))

st.subheader("Angles and positions")
shown = [n for n, v in values.items() if v is not None and n not in TIMING]
if shown:
    for i in range(0, len(shown), 3):
        for col, name in zip(st.columns(3), shown[i:i + 3]):
            card(col, name, values[name])
else:
    st.caption("None could be measured for this clip.")
unmeasured = {n: a.metrics.unavailable.get(n, "") for n, v in values.items() if v is None}
other_view = [n for n, why in unmeasured.items() if "view" in why]
if other_view:
    st.caption("Hip slide, head sway and turn need a face-on clip." if view == "dtl"
               else "Hips toward the ball needs a down-the-line clip.")
failed = [DISPLAY_NAMES.get(n, n) for n in unmeasured if n not in other_view]
if failed:
    st.caption("Could not measure: " + ", ".join(failed) + " (reasons under *All measurements* below).")
st.caption("Angles: in the picture (2D), from vertical. Positions: in torso lengths, from address "
           "(+ = toward the ball or the target). *Turn values are 2D proxies, not rotation angles.")

if saved_to is not None:
    st.caption(f"Saved to the swing library: `{saved_to}`")
else:
    st.caption(f"Could not save to the swing library: {save_error}")

# ---------------------------------------------------------------- details

with st.expander("Frame by frame"):
    last = len(jpegs) - 1
    start = frames.get("address") or 0
    if ("frame" not in st.session_state or st.session_state.get("_clip") != data["source"]
            or not 0 <= st.session_state["frame"] <= last):
        st.session_state["frame"] = int(min(max(start, 0), last))
        st.session_state["_clip"] = data["source"]
    st.session_state["frame"] = st.session_state["frame"]  # keeps the position when the range changes

    def _jump():
        f = frames.get(st.session_state["_jump"])
        if f is not None:
            st.session_state["frame"] = int(min(max(f, 0), last))

    c1, c2 = st.columns([1, 2])
    with c2:
        st.selectbox("Jump to detected phase", [p for p in PHASES if frames.get(p) is not None],
                     key="_jump", on_change=_jump, index=None, placeholder="choose a phase")
        st.slider("Frame", 0, last, key="frame")
        show = st.checkbox("Show skeleton", True)
        use_raw = st.checkbox("Raw keypoints (not smoothed)", False)
    idx = st.session_state["frame"]
    src = a.raw if use_raw else a.smooth
    with c1:
        pose = src.keypoints[idx]
        filled = None if (use_raw or src.filled is None) else src.filled[idx]
        st.image(overlay_rgb(jpegs[idx], pose, scale, filled, min_conf) if show else jpegs[idx],
                 use_container_width=True)
    with c2:
        near = [p for p in PHASES if frames.get(p) is not None and abs(frames[p] - idx) <= 2]
        st.markdown(f"**Frame {idx}**, t = {idx / fps_used:.3f} s" + (f" — detected **{near[0]}**" if near else ""))
        hl = a.labels.phase_at(idx) if a.labels else None
        if hl:
            st.markdown(f"Your hand label here: **{hl}**")
        conf = {k: float(pose[J[k], 2]) for k in ("left_wrist", "right_wrist", "left_hip", "right_hip")}
        st.caption("Keypoint confidence: " + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in conf.items()))
        st.caption("Orange = lead (left) side, cyan = trail (right) side.")

with st.expander("Phase details"):
    st.dataframe(phase_table(a), hide_index=True, use_container_width=True)
    if use_ball:
        st.caption(f"Impact: {a.impact_note}.")
    if use_shaft:
        st.caption(f"Shaft-parallel (experimental, unvalidated): {a.shaft_note or 'not estimated'}.")
    st.caption(
        "top = highest hands before peak hand speed; impact = the ball leaving the tee when a ball is found, "
        "otherwise the lowest hands after peak speed; takeaway = the start of the swing from body motion; "
        "address = the frame before it; finish = hands slow down after impact (see docs/phase_definitions.md).")
    for w in a.phases.warnings:
        st.caption(f"note: {w}")

with st.expander("All measurements"):
    st.dataframe(metric_table(a), hide_index=True, use_container_width=True)
    st.caption("No pass/fail thresholds; not checked against a reference measurement. See docs/metrics.md.")

with st.expander("Hand trajectory"):
    # drawing takes ~0.5 s, so draw only on change
    fig_key = (data["source"], id(seq_full), view, window_s, min_conf, data["labels"] is not None, fps_used,
               frames.get("impact"), trim)
    if st.session_state.get("_fig_key") != fig_key:
        st.session_state["_fig"], st.session_state["_fig_key"] = hand_figure(a), fig_key
    st.pyplot(st.session_state["_fig"])

with st.expander("Saved swings"):
    rows = library_table(load_swings(LIBRARY))
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(f"Every analysed swing is kept in `{LIBRARY}/` on this machine: its measurements "
               "(`swing.json`) and keypoints, not the video. Analysing the same video again updates its entry. "
               "This is what a later comparison with reference swings will read.")
