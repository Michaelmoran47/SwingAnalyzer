import numpy as np
import pytest

from swing.cli import main
from swing.demo import analyze
from swing.io import probe_video
from swing.phases import detect_phases
from swing.pose import J, PoseSequence
from swing.trim import (apply_window, detect_within, export_clip, find_swing_window, load_trim, save_trim)
from test_demo import _run, _scaled_seq, demo_dirs  # noqa: F401  (fixtures)
from test_phases import FPS, _seq_from_hands, synthetic_hands

SETUP_S = 4.0


def _long_clip(**kw):
    """A synthetic swing after a long wait at address."""
    hands, truth = synthetic_hands(still_s=SETUP_S, **kw)
    return _seq_from_hands(hands), truth


def test_window_cuts_the_setup_and_keeps_the_swing():
    seq, t = _long_clip()
    w = find_swing_window(seq)
    assert w.candidates == 1
    assert 0 < w.start < t["start"]  # setup trimmed, takeaway kept
    assert t["follow_end"] < w.end <= len(seq)
    assert w.length < len(seq)


def test_window_uses_video_frame_indices():
    hands, _ = synthetic_hands(still_s=SETUP_S)
    base = find_swing_window(_seq_from_hands(hands))
    shifted = find_swing_window(_seq_from_hands(hands, start_frame=500))
    assert (shifted.start, shifted.end) == (base.start + 500, base.end + 500)


def test_slow_dip_loses_to_the_real_downswing():
    swing, _ = synthetic_hands(still_s=2.0)
    practice, _ = synthetic_hands(still_s=2.0, down_s=1.5)  # a slow rehearsal
    w = find_swing_window(_seq_from_hands(np.vstack([practice, swing])))
    assert w.candidates > 1
    assert w.start > len(practice) / 2
    assert "check it" in w.note


def test_no_swing_when_hands_stay_low():
    hands = np.tile([500.0, 1000.0], (int(3 * FPS), 1))
    assert find_swing_window(_seq_from_hands(hands)) is None


def test_apply_window_masks_without_renumbering():
    seq, _ = _long_clip()
    out = apply_window(seq, 100, 200)
    assert len(out) == len(seq) and out.start_frame == seq.start_frame
    wrist = J["left_wrist"]
    assert np.isnan(out.keypoints[99, wrist, 0]) and np.isnan(out.keypoints[200, wrist, 0])
    assert out.keypoints[100, wrist, 0] == seq.keypoints[100, wrist, 0]
    assert out.keypoints[99, wrist, 2] == 0
    assert np.isfinite(seq.keypoints[99, wrist, 0])  # the input is untouched
    with pytest.raises(ValueError):
        apply_window(seq, len(seq) + 5, len(seq) + 10)


def test_detect_within_keeps_the_whole_clip_result_when_it_fits():
    seq, _ = _long_clip()
    w = find_swing_window(seq)
    res = detect_within(seq, w.start, w.end)
    assert res.frames == detect_phases(seq).frames
    assert not any("trimmed window" in m for m in res.warnings)


def test_detect_within_detects_inside_a_window_that_excludes_the_whole_clip_result():
    swing, t = synthetic_hands(still_s=2.0)
    two = _seq_from_hands(np.vstack([swing, swing]))
    full = detect_phases(two).frames
    # pick the other swing from the one the whole-clip pass chose
    first = full["impact"] < len(swing)
    start, end = (len(swing), 2 * len(swing)) if first else (0, len(swing))
    res = detect_within(two, start, end)
    assert all(start <= f < end for f in res.frames.values() if f is not None)
    assert any("trimmed window" in m for m in res.warnings)


def test_analyze_records_the_window():
    seq, _ = _scaled_seq()
    assert analyze(seq, "dtl").swing_window is None
    assert analyze(seq, "dtl", swing_window=(5, len(seq))).swing_window == (5, len(seq))


def test_save_and_load_trim(tmp_path):
    assert load_trim("a/clip.mov", tmp_path) is None
    save_trim("a/clip.mov", 10, 90, tmp_path)
    assert load_trim("other/clip.mov", tmp_path) == (10, 90)
    with pytest.raises(ValueError):
        save_trim("clip.mov", 9, 9, tmp_path)
    (tmp_path / "clip.json").write_text("not json")
    assert load_trim("clip.mov", tmp_path) is None


def test_export_clip(synthetic_video, tmp_path):
    out = tmp_path / "cut.mp4"
    info = probe_video(synthetic_video)
    assert export_clip(synthetic_video, out, 2, 7, info.fps) == 5
    assert probe_video(out).frame_count == 5
    with pytest.raises(ValueError):
        export_clip(synthetic_video, synthetic_video, 0, 5, info.fps)


def test_cli_trim(tmp_path, capsys):
    seq, _ = _long_clip()
    kp = tmp_path / "clip.npz"
    seq.save(kp)
    assert main(["trim", str(kp)]) == 0
    assert "swing window: frames" in capsys.readouterr().out
    assert main(["trim", str(kp), "--start", "5", "--end", "50"]) == 0
    assert "frames 5-49" in capsys.readouterr().out
    PoseSequence(seq.keypoints[:50], seq.fps, seq.width, seq.height, "t").save(kp)  # setup only
    assert main(["trim", str(kp)]) == 1


def test_app_trim_modes(demo_dirs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SWING_TRIMS_DIR", str(tmp_path / "trims"))
    at = _run()
    assert not at.exception
    mode = next(r for r in at.radio if r.label == "Trim to the swing")
    assert mode.value == "Auto"
    frame = next(s for s in at.slider if s.label == "Frame")
    auto_range = (frame.min, frame.max)

    next(r for r in at.radio if r.label == "Trim to the swing").set_value("Whole clip").run()
    assert not at.exception
    whole = next(s for s in at.slider if s.label == "Frame")
    assert whole.min == 0 and whole.max >= auto_range[1]

    next(r for r in at.radio if r.label == "Trim to the swing").set_value("Manual").run()
    next(s for s in at.slider if s.label.startswith("Frames to keep")).set_value((20, 120)).run()
    assert not at.exception
    frame = next(s for s in at.slider if s.label == "Frame")
    assert (frame.min, frame.max) == (20, 119) and 20 <= frame.value <= 119
    # a smoothing change must not discard the hand-set window
    next(s for s in at.slider if s.label.startswith("Smoothing")).set_value(0.08).run()
    assert next(s for s in at.slider if s.label.startswith("Frames to keep")).value == (20, 120)
    next(b for b in at.button if b.label == "Save this trim").click().run()
    assert not at.exception
    assert load_trim("swing.mp4", tmp_path / "trims") == (20, 120)
