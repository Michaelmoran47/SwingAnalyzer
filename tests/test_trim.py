import numpy as np
import pytest

from swing.cli import main
from swing.demo import analyze
from swing.io import probe_video
from swing.pose import J, PoseSequence
from swing.trim import crop_labels, crop_sequence, export_clip, find_swing_window, load_trim, save_trim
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


def test_crop_sequence_renumbers_from_zero():
    seq, _ = _long_clip()
    out = crop_sequence(seq, 100, 200)
    assert len(out) == 100 and out.start_frame == 0
    assert np.array_equal(out.keypoints, seq.keypoints[100:200], equal_nan=True)
    out.keypoints[0] = 0
    assert seq.keypoints[100, J["left_wrist"], 0] != 0  # a copy, not a view
    shifted = crop_sequence(_seq_from_hands(synthetic_hands()[0], start_frame=500), 520, 540)
    assert len(shifted) == 20
    with pytest.raises(ValueError):
        crop_sequence(seq, len(seq) + 5, len(seq) + 10)


def test_cropped_clip_is_analysed_from_frame_zero():
    seq, t = _long_clip()
    w = find_swing_window(seq)
    full = analyze(seq, "dtl")
    cropped = analyze(crop_sequence(seq, w.start, w.end), "dtl", crop_start=w.start)
    assert cropped.crop_start == w.start and len(cropped.smooth) == w.length
    for phase in ("top", "impact"):
        assert abs(cropped.phases.frames[phase] + w.start - full.phases.frames[phase]) <= 2
    assert cropped.phases.frames["top"] < w.length


def test_crop_labels_shift_and_drop():
    from swing.labels import PhaseLabels

    lab = PhaseLabels("v.mov", 240.0, 1000, {"takeaway": 120, "impact": 300, "finish": 900}, ranges={"top": (280, 320)})
    out = crop_labels(lab, 100, 500)
    assert out.frame_count == 400 and out.labels == {"takeaway": 20, "impact": 200}
    assert out.ranges == {"top": (180, 220)}
    assert crop_labels(lab, 400, 500).ranges == {}


def test_cues_read_the_video_at_the_crop_offset(monkeypatch):
    import swing.impact_cue as ic
    import swing.shaft as sh

    seen = []
    for mod in (ic, sh):
        monkeypatch.setattr(mod, "iter_frames", lambda v, a, b: seen.append((a, b)) or iter(()))
    seq, _ = _long_clip()
    frames = {"address": 10, "takeaway": 20, "top": 80, "impact": 100}
    ic.ball_cue("v.mov", seq, frames, offset=300)
    sh.shaft_cue("v.mov", seq, frames, offset=300)
    assert seen[0][0] == 300 and seen[0][1] > 300
    assert seen[1] == (300, 381)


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
    assert auto_range[0] == 0  # the cropped clip starts at frame 0

    next(r for r in at.radio if r.label == "Trim to the swing").set_value("Manual").run()
    next(s for s in at.slider if s.label.startswith("Original frames to keep")).set_value((20, 120)).run()
    assert not at.exception
    frame = next(s for s in at.slider if s.label == "Frame")
    assert (frame.min, frame.max) == (0, 99) and 0 <= frame.value <= 99
    # a smoothing change must not discard the hand-set window
    next(s for s in at.slider if s.label.startswith("Smoothing")).set_value(0.08).run()
    assert next(s for s in at.slider if s.label.startswith("Original frames to keep")).value == (20, 120)
    next(b for b in at.button if b.label == "Save this trim").click().run()
    assert not at.exception
    assert load_trim("swing.mp4", tmp_path / "trims") == (20, 120)
