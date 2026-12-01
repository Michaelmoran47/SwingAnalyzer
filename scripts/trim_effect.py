"""Phase frames on the whole clip vs the clip cropped to the swing first, next to the hand labels.

Run from the repo root after the keypoints exist in outputs/ (see docs/trim.md).
"""
from swing.pose import PoseSequence
from swing.smoothing import smooth_sequence
from swing.phases import detect_phases
from swing.trim import find_swing_window, crop_sequence
from swing.labels import PhaseLabels
import dataclasses
for f, lab, fps in [("IMG_6004","IMG_6004",None),("IMG_6003","IMG_6003",239.5),("Recording 2026-11-12 111015","Recording 2026-11-12 111015",None)]:
    raw = PoseSequence.load(f"outputs/{f}.npz")
    if fps: raw = dataclasses.replace(raw, fps=fps)
    s = smooth_sequence(raw)
    w = find_swing_window(s)
    L = PhaseLabels.load(f"data/labels/{lab}.json")
    full = detect_phases(s).frames
    crop = detect_phases(smooth_sequence(crop_sequence(raw, w.start, w.end))).frames
    print(f, "window", w.start, w.end)
    for p in ("address","takeaway","top","impact","finish"):
        t = L.labels.get(p); rng = L.ranges.get(p)
        c = crop[p] + w.start if crop[p] is not None else None
        print(f"  {p:9} label {t if t is not None else rng}  whole {full[p]}  cropped(orig frames) {c}  cropped(own frames) {crop[p]}")
