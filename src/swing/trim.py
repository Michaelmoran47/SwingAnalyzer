"""Find the swing inside a longer clip, so setup and waiting are not analysed.

The signature used: in a full swing the hands go above the shoulders twice, at the top of the
backswing and in the follow-through, with a short dip through impact between them. Setup,
waggles and standing at address never put the hands above the shoulders. This holds from any
camera view and at any playback speed, so no timing thresholds are involved in *finding* the
swing. With several candidates (practice swings, a looping video) the pair with the shortest
dip is taken: a real downswing is the quickest way from high hands to high hands.

The window runs from before the takeaway to after the follow-through, with margins sized
relative to the swing itself. Trimming does **not** renumber frames: keypoints outside the
window are masked as missing, so frame indices (and hand labels) still refer to the video.

It cannot find half swings, chips or putts (hands never get above the shoulders), or a clip
that stops before the follow-through; use a manual window then.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from swing.phases.detect import hand_signal, torso_length
from swing.pose.base import J, PoseSequence

LEAVE_ADDRESS_TORSO = 0.15  # the swing has started once the hands are this far from their address spot
PRE_SWING_FRACTION, PRE_MIN_S = 0.8, 0.75  # margin before the start, as a share of swing length / seconds
POST_SWING_FRACTION, POST_MIN_S = 0.6, 0.6  # margin after the hands rise in the follow-through


@dataclass(frozen=True)
class SwingWindow:
    start: int  # first frame to keep (video frame index)
    end: int  # one past the last frame to keep
    candidates: int = 1  # how many high-dip-high patterns were found
    note: str = ""

    @property
    def length(self) -> int:
        return self.end - self.start


def hand_height_segments(seq: PoseSequence) -> list[tuple[str, int, int]]:
    """Alternating ``("low"|"high", first, last)`` stretches, as indices into ``seq``.

    "High" starts when the hands rise above the shoulders; "low" when they drop below the middle
    of the torso. In between, the previous state holds (hysteresis, so a flicker cannot split a
    stretch), and frames with missing joints change nothing.
    """
    k = seq.keypoints
    hands = hand_signal(seq)[:, 1]
    with np.errstate(all="ignore"):
        sh = _mean_y(k, "left_shoulder", "right_shoulder")
        hip = _mean_y(k, "left_hip", "right_hip")
    mid = (sh + hip) / 2.0
    segments: list[list] = []
    state = None
    for i in range(len(seq)):
        if not (np.isfinite(hands[i]) and np.isfinite(sh[i]) and np.isfinite(mid[i])):
            continue
        new = "high" if hands[i] < sh[i] else ("low" if hands[i] > mid[i] else state)  # y grows downward
        if new is None:
            continue
        if new != state:
            segments.append([new, i, i])
            state = new
        else:
            segments[-1][2] = i
    return [(s, a, b) for s, a, b in segments]


def _mean_y(k: np.ndarray, a: str, b: str) -> np.ndarray:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(k[:, [J[a], J[b]], 1], axis=1)


def find_swing_window(seq: PoseSequence) -> SwingWindow | None:
    """The window holding the swing, or ``None`` if no high-dip-high pattern is found.

    ``seq`` should be smoothed. Frame numbers returned are video frame indices.
    """
    segs = hand_height_segments(seq)
    pairs = []  # (dip length, backswing-high index, follow-through-high index)
    for i in range(len(segs) - 2):
        if segs[i][0] == "high" and segs[i + 1][0] == "low" and segs[i + 2][0] == "high":
            pairs.append((segs[i + 1][2] - segs[i + 1][1] + 1, i, i + 2))
    if not pairs:
        return None
    _, i, j = min(pairs)
    top_start, follow_start = segs[i][1], segs[j][1]

    hands = hand_signal(seq)
    torso = torso_length(seq)
    low_before = segs[i - 1] if i > 0 and segs[i - 1][0] == "low" else None
    if low_before is None:
        swing_start = top_start  # the clip starts mid-backswing: nothing earlier to trim from
    else:
        stretch = hands[low_before[1]:top_start]
        with np.errstate(all="ignore"):
            address = np.nanmedian(stretch, axis=0)
        near = np.flatnonzero(np.linalg.norm(stretch - address, axis=1) <= LEAVE_ADDRESS_TORSO * torso)
        swing_start = low_before[1] + int(near[-1]) if len(near) else top_start
    swing = max(1, follow_start - swing_start)
    start = swing_start - int(round(max(PRE_SWING_FRACTION * swing, PRE_MIN_S * seq.fps)))
    end = follow_start + int(round(max(POST_SWING_FRACTION * swing, POST_MIN_S * seq.fps))) + 1
    start, end = max(0, start), min(len(seq), end)
    note = f"swing found at frames {start + seq.start_frame}-{end + seq.start_frame - 1}"
    if len(pairs) > 1:
        note += (f"; {len(pairs)} swing-like patterns in the clip, took the one with the quickest downswing: "
                 "check it, or set the window by hand")
    return SwingWindow(start + seq.start_frame, end + seq.start_frame, len(pairs), note)


def apply_window(seq: PoseSequence, start: int, end: int) -> PoseSequence:
    """``seq`` with every frame outside ``[start, end)`` (video indices) masked as missing."""
    lo, hi = max(0, start - seq.start_frame), min(len(seq), end - seq.start_frame)
    if hi <= lo:
        raise ValueError(f"empty window {start}-{end} for a sequence covering "
                         f"{seq.start_frame}-{seq.start_frame + len(seq) - 1}")
    k = seq.keypoints.copy()
    outside = np.ones(len(seq), bool)
    outside[lo:hi] = False
    k[outside, :, :2] = np.nan
    k[outside, :, 2] = 0.0
    filled = None
    if seq.filled is not None:
        filled = seq.filled.copy()
        filled[outside] = False
    return replace(seq, keypoints=k, filled=filled)


# --------------------------------------------------------------------------- a saved manual window

def trim_path(video: str | Path, trims_dir: str | Path = "outputs/trims") -> Path:
    return Path(trims_dir) / f"{Path(video).stem}.json"


def save_trim(video: str | Path, start: int, end: int, trims_dir: str | Path = "outputs/trims") -> Path:
    if not 0 <= start < end:
        raise ValueError(f"need 0 <= start < end, got {start}, {end}")
    p = trim_path(video, trims_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"start": int(start), "end": int(end)}))
    return p


def load_trim(video: str | Path, trims_dir: str | Path = "outputs/trims") -> tuple[int, int] | None:
    p = trim_path(video, trims_dir)
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text())
        start, end = int(d["start"]), int(d["end"])
    except (ValueError, KeyError, TypeError):
        return None
    return (start, end) if 0 <= start < end else None


# --------------------------------------------------------------------------- writing a cropped copy

def export_clip(video: str | Path, out: str | Path, start: int, end: int, fps: float) -> int:
    """Write frames ``[start, end)`` of ``video`` to ``out`` (re-encoded mp4). Returns frames written."""
    import cv2

    from swing.io import iter_frames

    out = Path(out)
    if out.resolve() == Path(video).resolve():
        raise ValueError("refusing to overwrite the source video")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, n = None, 0
    try:
        for _, frame in iter_frames(video, start, end):
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise OSError(f"Could not open {out} for writing")
            writer.write(frame)
            n += 1
    finally:
        if writer is not None:
            writer.release()
    if n == 0:
        raise ValueError(f"no frames in the range {start}-{end}")
    return n


# --------------------------------------------------------------------------- detection with a window

def detect_within(smooth: PoseSequence, start: int, end: int):
    """Phase detection for a clip trimmed to ``[start, end)``.

    The whole clip is analysed first, and kept if every detected phase falls inside the window:
    the quiet setup frames are where the takeaway rule learns the clip's noise level, so cutting
    them out made takeaway *worse* on one labelled clip (+15 to +40 frames). Only when the
    whole-clip result lands outside the window (setup movement fooled it, or you chose another
    swing) is detection run again on the window alone, and a warning says so.
    """
    from swing.phases import detect_phases

    full = detect_phases(smooth)
    found = [f for f in full.frames.values() if f is not None]
    if found and all(start <= f < end for f in found):
        return full
    res = detect_phases(apply_window(smooth, start, end))
    res.warnings.append("phases were detected inside the trimmed window only (the whole-clip result fell outside it)")
    return res
