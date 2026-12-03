import json

import numpy as np

from swing.demo import analyze, format_value
from swing.library import (build_record, library_table, load_swings, normalized_poses, save_swing, swing_id,
                           video_digest)
from swing.pose import J
from test_demo import _scaled_seq


def _record(view="dtl", digest="ab" * 32):
    seq, _ = _scaled_seq()
    a = analyze(seq, view)
    return a, build_record(a, video_name="My Swing.MOV", digest=digest, backend="mediapipe",
                           frame_count=len(seq), crop=(0, len(seq)))


def test_record_holds_timing_angles_phases_and_poses():
    a, r = _record()
    assert r["id"] == swing_id("My Swing.MOV", "ab" * 32) and r["id"].startswith("My_Swing-")
    assert r["view"] == "dtl" and r["golfer"]["handedness"] == "right"
    assert r["timing"]["tempo_ratio"] == round(a.metrics.values["tempo_ratio"], 4)
    assert r["measurements"]["spine_angle_address_deg"]["unit"] == "deg"
    assert "hip_slide_impact_torso" in r["unavailable"]  # not measurable down-the-line
    top = a.phases.frames["top"]
    assert r["phases"]["top"]["frame"] == top
    assert abs(r["phases"]["top"]["time_s"] - top / a.smooth.fps) < 1e-3
    assert set(r["poses"]) >= {"address", "top", "impact"}
    json.dumps(r)  # plain JSON


def test_poses_are_relative_to_the_hips_in_torso_lengths():
    a, r = _record()
    hip = r["poses"]["address"][J["left_hip"]]
    shoulder = r["poses"]["address"][J["left_shoulder"]]
    assert abs(hip[0]) < 1e-3 and abs(hip[1]) < 1e-3
    assert abs(shoulder[1] + 1.0) < 1e-3  # the synthetic shoulders sit one torso length above the hips
    assert normalized_poses(a.smooth, {"top": 10}) is None  # no address: no reference


def test_save_is_idempotent_and_replaces_on_change(tmp_path):
    a, r = _record()
    folder, written = save_swing(r, a.raw, tmp_path)
    assert written and (folder / "swing.json").is_file() and (folder / "keypoints.npz").is_file()
    stamp = json.loads((folder / "swing.json").read_text())["saved_at"]
    assert save_swing(r, a.raw, tmp_path) == (folder, False)  # same content: nothing written
    a2, r2 = _record(view="fo")
    _, written = save_swing(r2, a2.raw, tmp_path)
    assert written  # same video, new settings: same entry, updated
    recs = load_swings(tmp_path)
    assert len(recs) == 1 and recs[0]["view"] == "fo" and recs[0]["saved_at"] >= stamp
    row = library_table(recs)[0]
    assert row["video"] == "My Swing.MOV" and row["view"] == "fo"


def test_load_skips_broken_records(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "swing.json").write_text("{nope")
    assert load_swings(tmp_path) == []


def test_video_digest_follows_content(tmp_path):
    a, b = tmp_path / "a.mov", tmp_path / "b.mov"
    a.write_bytes(b"swing")
    b.write_bytes(b"swing")
    assert video_digest(a) == video_digest(b) != video_digest(__file__)


def test_format_value():
    assert format_value("spine_angle_top_deg", 31.24) == "31.2°"
    assert format_value("backswing_s", 0.8) == "0.80 s"
    assert format_value("tempo_ratio", 3.04) == "3.0 : 1"
    assert format_value("hip_slide_top_torso", 0.1) == "+0.10"
    assert format_value("tempo_ratio", None) == "–"
    assert np.isfinite(1)
