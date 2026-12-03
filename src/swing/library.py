"""A local library of analysed swings, saved automatically by the demo.

Each swing is a folder ``<library>/<id>/`` holding

* ``swing.json``: what was measured (phases, timing, angles and positions, the poses at the key
  phases) plus where it came from (video name and content hash, frame rate, pose backend, crop).
* ``keypoints.npz``: the raw keypoints of the analysed (cropped) clip, so the analysis can be
  redone later with better rules without the video.

The video itself is not copied. The id comes from the video's content, so analysing the same
video again replaces its record instead of adding a duplicate.

The record is laid out for the next step, comparing a swing with reference swings: phases and
timing in seconds, and poses at each key phase in a camera-independent frame (origin at the
hips at address, units of torso length, image axes, y down). Every value is a 2D image-plane
measurement from one camera view, with the same caveats as in docs/metrics.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from swing.labels import PHASES
from swing.pose import PoseSequence

SCHEMA_VERSION = 1
LIBRARY_DIR = "outputs/swings"
TIMING = ("backswing_s", "downswing_s", "tempo_ratio")


def video_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of the file's bytes (identifies a video regardless of its name or folder)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def swing_id(video_name: str, digest: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(video_name).stem).strip("._") or "swing"
    return f"{stem[:40]}-{digest[:10]}"


def normalized_poses(smooth: PoseSequence, frames: dict[str, int | None]) -> dict[str, list] | None:
    """Keypoints at each found phase: origin = hip midpoint at address, unit = torso length at address.

    Returns ``{phase: [[x, y, confidence] * 17]}`` (``None`` for missing joints), or ``None`` when
    there is no address frame or the torso is not visible there.
    """
    from swing.metrics import geometry as g

    a = frames.get("address")
    if a is None:
        return None
    k = smooth.keypoints
    ref = g.reference_pose(k, a - smooth.start_frame, smooth.fps)
    torso = g.torso_length(ref)
    origin = g.mid(ref, "left_hip", "right_hip")[0]
    if not (np.isfinite(torso) and torso > 0 and np.isfinite(origin).all()):
        return None
    out = {}
    for p in PHASES:
        f = frames.get(p)
        if f is None:
            continue
        pose = k[f - smooth.start_frame]
        out[p] = [[None, None, 0.0] if not np.isfinite(j[:2]).all()
                  else [round(float((j[0] - origin[0]) / torso), 4), round(float((j[1] - origin[1]) / torso), 4),
                        round(float(j[2]), 3)]
                  for j in pose]
    return out


def build_record(a, *, video_name: str, digest: str, backend: str, frame_count: int,
                 crop: tuple[int, int] | None = None) -> dict:
    """The JSON record for one analysed swing. ``a`` is a ``swing.demo.Analysis``."""
    from swing.demo import METRIC_INFO, _phase_source

    fps = a.smooth.fps
    f = a.phases.frames
    v = a.metrics.values

    def num(x, nd=4):
        return None if x is None else round(float(x), nd)

    return {
        "schema_version": SCHEMA_VERSION,
        "id": swing_id(video_name, digest),
        "golfer": {"handedness": "right"},  # assumed throughout the analysis
        "view": a.view,
        "source": {
            "video": video_name,
            "sha256": digest,
            "frame_count": int(frame_count),
            "fps": round(float(fps), 3),
            "fps_stamped_in_file": None if a.stamped_fps is None else round(float(a.stamped_fps), 3),
            "pose_backend": backend,
            "crop": None if crop is None else {"start": int(crop[0]), "end": int(crop[1])},
        },
        "plausible": bool(a.phases.plausible),
        "warnings": list(a.phases.warnings),
        "phases": {p: {"frame": int(f[p]), "time_s": num(f[p] / fps), "from": _phase_source(a, p)}
                   for p in PHASES if f.get(p) is not None},
        "timing": {k: num(v.get(k)) for k in TIMING},
        "measurements": {k: {"value": num(x), "unit": METRIC_INFO.get(k, ("", ""))[0]}
                         for k, x in v.items() if k not in TIMING},
        "unavailable": dict(a.metrics.unavailable),
        "poses": normalized_poses(a.smooth, f),
        "keypoints_file": "keypoints.npz",
    }


def _same(a: dict, b: dict) -> bool:
    strip = lambda d: {k: x for k, x in d.items() if k != "saved_at"}  # noqa: E731
    return strip(a) == strip(b)


def save_swing(record: dict, raw: PoseSequence, library_dir: str | Path = LIBRARY_DIR) -> tuple[Path, bool]:
    """Write ``record`` and the raw keypoints. Returns ``(folder, written)``.

    Nothing is written when the stored record already says the same thing, so calling this on
    every page refresh is cheap. Files are replaced atomically.
    """
    folder = Path(library_dir) / record["id"]
    target = folder / "swing.json"
    if target.is_file():
        try:
            if _same(json.loads(target.read_text(encoding="utf-8")), record):
                return folder, False
        except (OSError, ValueError):
            pass  # unreadable: rewrite it
    folder.mkdir(parents=True, exist_ok=True)
    record = {**record, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=folder)
    os.close(fd)
    raw.save(tmp)
    os.replace(tmp, folder / record["keypoints_file"])
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=folder)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    os.replace(tmp, target)
    return folder, True


def load_swings(library_dir: str | Path = LIBRARY_DIR) -> list[dict]:
    """Every readable record in the library, newest first."""
    out = []
    for p in Path(library_dir).glob("*/swing.json"):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r.get("saved_at", ""), reverse=True)


def library_table(records: list[dict]) -> list[dict]:
    """One row per saved swing, for display."""
    rows = []
    for r in records:
        t = r.get("timing", {})
        m = r.get("measurements", {})
        rows.append({
            "saved": (r.get("saved_at") or "")[:16].replace("T", " "),
            "video": r.get("source", {}).get("video"),
            "view": r.get("view"),
            "backswing (s)": t.get("backswing_s"),
            "downswing (s)": t.get("downswing_s"),
            "tempo": t.get("tempo_ratio"),
            "spine at address (deg)": (m.get("spine_angle_address_deg") or {}).get("value"),
            "id": r.get("id"),
        })
    return rows
