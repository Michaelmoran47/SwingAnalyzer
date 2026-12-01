"""Command-line interface: ``swing info|overlay``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from swing.io import probe_video


def _cmd_info(args: argparse.Namespace) -> int:
    info = probe_video(args.video)
    print(f"path:       {info.path}")
    print(f"resolution: {info.width}x{info.height} (orientation applied)")
    print(f"fps:        {info.fps:.3f}")
    print(f"frames:     {info.frame_count}")
    print(f"duration:   {info.duration_s:.3f} s (of recorded time)")
    for w in info.warnings:
        print(f"warning:    {w}")
    return 0


def _cmd_label(args: argparse.Namespace) -> int:
    from swing.label_tool import run

    labels = run(args.video, args.labels, args.keypoints, args.max_height)
    print(f"labels: {labels.labels}")
    for msg in labels.problems():
        print(f"warning: {msg}")
    return 0


def _cmd_annotate_wrists(args: argparse.Namespace) -> int:
    from swing.annotations import default_annotation_path, sample_frames
    from swing.io import probe_video
    from swing.labels import PhaseLabels, default_label_path
    from swing.wrist_tool import run

    start, end = args.start, args.end
    lp = default_label_path(args.video)
    if (start is None or end is None) and lp.exists():
        lab = PhaseLabels.load(lp).labels
        start = lab.get("takeaway") if start is None else start
        end = lab.get("finish") if end is None else end
    n = probe_video(args.video).frame_count
    start = 0 if start is None else start
    end = n - 1 if end is None else end
    samples = sample_frames(start, end, args.step)
    path = args.annotations or default_annotation_path(args.video)
    print(f"{len(samples)} sample frames: {samples[0]}..{samples[-1]} every {args.step}")
    ann = run(args.video, path, samples, tuple(args.crop_y) if args.crop_y else None, args.max_height)
    done = [s for s in samples if s in ann.complete_frames()]
    print(f"annotated both wrists on {len(done)}/{len(samples)} sample frames -> {path}")
    return 0


def _cmd_phases(args: argparse.Namespace) -> int:
    from swing.labels import PhaseLabels
    from swing.phases import compare, detect_phases
    from swing.pose import PoseSequence
    from swing.smoothing import smooth_sequence

    seq = PoseSequence.load(args.keypoints)
    if args.fps:
        from dataclasses import replace

        seq = replace(seq, fps=args.fps)
    if not args.no_smooth:
        seq = smooth_sequence(seq)
    res = detect_phases(seq)
    ball_note = None
    if args.video:
        from swing.impact_cue import ball_cue, refine_impact

        res, ball_note = refine_impact(res, ball_cue(args.video, seq, res.frames))
    shaft_note = None
    if args.shaft:
        if not args.video:
            raise ValueError("--shaft needs --video (the club is found in the picture)")
        from swing.shaft import refine_shaft, shaft_cue

        res, shaft_note = refine_shaft(res, shaft_cue(args.video, seq, res.frames))
    labels = PhaseLabels.load(args.labels) if args.labels else None
    rows = {e.phase: e for e in compare(res, labels)} if labels else {}
    print(f"{'phase':14} {'frame':>6} {'time_s':>7}" + (f" {'label':>7} {'err_fr':>7} {'err_ms':>8}  scored" if labels else ""))
    for ph, f in res.frames.items():
        line = f"{ph:14} {'-' if f is None else f:>6} {'-' if f is None else format(f / seq.fps, '.3f'):>7}"
        if labels:
            e = rows[ph]
            line += (f" {e.label_text:>7}"
                     f" {'-' if e.error_frames is None else format(e.error_frames, '+d'):>7}"
                     f" {'-' if e.error_ms is None else format(e.error_ms, '+.1f'):>8}"
                     f"  {'yes' if e.validated else 'no (threshold-defined)'}")
        print(line)
    for w in res.warnings:
        print(f"warning: {w}")
    if ball_note:
        print(f"note: {ball_note}")
    if shaft_note:
        print(f"note (experimental): {shaft_note}")
    from swing.labels import CORE_PHASES

    return 0 if all(res.frames.get(p) is not None for p in CORE_PHASES) else 1


def _cmd_metrics(args: argparse.Namespace) -> int:
    import json

    from swing.metrics import compute_metrics
    from swing.phases import detect_phases
    from swing.pose import PoseSequence
    from swing.smoothing import smooth_sequence

    seq = PoseSequence.load(args.keypoints)
    if args.fps:
        from dataclasses import replace

        seq = replace(seq, fps=args.fps)
    if not args.no_smooth:
        seq = smooth_sequence(seq)
    phases = detect_phases(seq)
    ball_note = None
    if args.video:
        from swing.impact_cue import ball_cue, refine_impact

        phases, ball_note = refine_impact(phases, ball_cue(args.video, seq, phases.frames))
    rep = compute_metrics(seq, phases, args.view)
    print(f"view: {args.view}   phases: " + ", ".join(
        f"{p}={'-' if f is None else f}" for p, f in phases.frames.items()))
    for name, v in rep.values.items():
        if v is not None:
            print(f"  {name:34s} {v:9.3f}")
    for name, why in rep.unavailable.items():
        print(f"  {name:34s} unavailable: {why}")
    if ball_note:
        print(f"note: {ball_note}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"view": rep.view, "phases": phases.frames, "values": rep.values,
             "unavailable": rep.unavailable}, indent=2) + "\n")
        print(f"json -> {args.json}")
    return 0


def _cmd_trim(args: argparse.Namespace) -> int:
    from swing.pose import PoseSequence
    from swing.smoothing import smooth_sequence
    from swing.trim import export_clip, find_swing_window, save_trim

    seq = smooth_sequence(PoseSequence.load(args.keypoints))
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else seq.start_frame
        end = args.end if args.end is not None else seq.start_frame + len(seq)
        if not 0 <= start < end:
            raise ValueError(f"need 0 <= --start < --end, got {start}, {end}")
        note = "window set by you"
    else:
        window = find_swing_window(seq)
        if window is None:
            print("no swing found (hands never went above the shoulders, dipped and went above again); "
                  "set the window yourself with --start and --end", file=sys.stderr)
            return 1
        start, end, note = window.start, window.end, window.note
    total = seq.start_frame + len(seq)
    print(f"swing window: frames {start}-{end - 1} of {total} ({end - start} frames, "
          f"{(end - start) / seq.fps:.2f} s at {seq.fps:.1f} fps)")
    print(note)
    if (args.save or args.output) and not args.video:
        raise ValueError("--save and -o need --video")
    if args.save:
        print(f"saved -> {save_trim(args.video, start, end)} (the demo and label tool use it)")
    if args.output:
        from swing.io import probe_video

        n = export_clip(args.video, args.output, start, end, probe_video(args.video).fps)
        print(f"cropped copy ({n} frames) -> {args.output}")
    return 0


def _cmd_overlay(args: argparse.Namespace) -> int:
    from swing.pose import PoseSequence, estimate_video, get_estimator
    from swing.render import write_overlay_video

    info = probe_video(args.video)
    for w in info.warnings:
        print(f"warning: {w}", file=sys.stderr)

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"\rpose {done}/{total}", end="", file=sys.stderr, flush=True)

    if args.load_keypoints:
        seq = PoseSequence.load(args.load_keypoints)
    else:
        kw = ({"device": args.device, "mode": args.rtm_mode}
              if args.backend == "rtmpose" else {})
        with get_estimator(args.backend, **kw) as est:
            seq = estimate_video(args.video, est, args.start, args.end, progress)
        print(file=sys.stderr)

    if args.smooth:
        from swing.smoothing import smooth_sequence

        seq = smooth_sequence(seq, args.min_conf, window_s=args.smooth_window)
    det = int(seq.detected.sum())
    print(f"detected a person in {det}/{len(seq)} frames")
    if args.keypoints:
        Path(args.keypoints).parent.mkdir(parents=True, exist_ok=True)
        seq.save(args.keypoints)
        print(f"keypoints -> {args.keypoints}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = write_overlay_video(args.video, seq, out, args.min_conf, args.playback_fps)
    print(f"overlay ({n} frames @ {args.playback_fps or seq.fps:g} fps playback) -> {out}")
    return 0 if det else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="swing", description="Golf swing analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("info", help="print video properties")
    pi.add_argument("video")
    pi.set_defaults(func=_cmd_info)

    po = sub.add_parser("overlay", help="render a skeleton overlay video")
    po.add_argument("video")
    po.add_argument("-o", "--output", default="outputs/overlay.mp4")
    po.add_argument("--backend", default="mediapipe")
    po.add_argument("--device", default="cpu", help="rtmpose only: cpu or cuda")
    po.add_argument("--rtm-mode", default="balanced",
                    choices=["lightweight", "balanced", "performance"], help="rtmpose model size")
    po.add_argument("--keypoints", help="also save keypoints to this .npz")
    po.add_argument("--start", type=int, default=0, help="first frame index")
    po.add_argument("--end", type=int, default=None, help="end frame index (exclusive)")
    po.add_argument("--load-keypoints", help="reuse a saved .npz instead of running pose")
    po.add_argument("--playback-fps", type=float, default=None,
                    help="output playback rate (e.g. 30 for smooth slow-mo); default = source fps")
    po.add_argument("--smooth", action="store_true", help="fill gaps and smooth keypoints")
    po.add_argument("--smooth-window", type=float, default=0.06,
                    help="Savitzky-Golay window in seconds (default 0.06)")
    po.add_argument("--min-conf", type=float, default=0.3)
    po.set_defaults(func=_cmd_overlay)

    pl = sub.add_parser("label", help="hand-label swing phases frame by frame")
    pl.add_argument("video")
    pl.add_argument("--labels", help="label file (default data/labels/<video stem>.json)")
    pl.add_argument("--keypoints", help="optional .npz to show a skeleton (toggle with k)")
    pl.add_argument("--max-height", type=int, default=900, help="window height in px")
    pl.set_defaults(func=_cmd_label)

    pa = sub.add_parser("annotate-wrists",
                        help="click the wrists on every Nth frame (ground truth for scoring pose backends)")
    pa.add_argument("video")
    pa.add_argument("--annotations", help="output JSON (default data/annotations/<stem>_wrists.json)")
    pa.add_argument("--start", type=int, help="first sample frame (default: takeaway label, else 0)")
    pa.add_argument("--end", type=int, help="last sample frame (default: finish label, else last frame)")
    pa.add_argument("--step", type=int, default=10, help="sample every Nth frame (default 10)")
    pa.add_argument("--crop-y", type=int, nargs=2, metavar=("Y0", "Y1"),
                    help="show only these rows (px) to magnify the golfer, e.g. 300 1500")
    pa.add_argument("--max-height", type=int, default=1000, help="window height in px")
    pa.set_defaults(func=_cmd_annotate_wrists)

    pp = sub.add_parser("phases", help="detect swing phases from a RAW keypoints .npz")
    pp.add_argument("keypoints", help=".npz from `swing overlay --keypoints` (unsmoothed)")
    pp.add_argument("--labels", help="hand-label JSON to score against")
    pp.add_argument("--no-smooth", action="store_true", help="input is already smoothed")
    pp.add_argument("--video", help="the clip itself: refine impact from the ball leaving the tee "
                    "(reads the video; falls back to the hands if no ball is found)")
    pp.add_argument("--shaft", action="store_true", help="also estimate the shaft-parallel checkpoint "
                    "in the backswing from the picture (EXPERIMENTAL, unvalidated; needs --video)")
    pp.add_argument("--fps", type=float, help="capture frame rate to use instead of the file's, "
                    "for slo-mo clips re-timed to play slowly (e.g. 240). Your claim; not verified")
    pp.set_defaults(func=_cmd_phases)

    pm = sub.add_parser("metrics", help="compute swing metrics from a RAW keypoints .npz")
    pm.add_argument("keypoints")
    pm.add_argument("--view", required=True, choices=["dtl", "fo"],
                    help="camera view of this clip: down-the-line or face-on")
    pm.add_argument("--no-smooth", action="store_true", help="input is already smoothed")
    pm.add_argument("--video", help="the clip itself: refine impact from the ball leaving the tee "
                    "(reads the video; falls back to the hands if no ball is found)")
    pm.add_argument("--fps", type=float, help="capture frame rate to use instead of the file's, "
                    "for slo-mo clips re-timed to play slowly (e.g. 240). Your claim; not verified")
    pm.add_argument("--json", help="also write results to this file")
    pm.set_defaults(func=_cmd_metrics)

    pt = sub.add_parser("trim", help="find the swing inside a clip (and optionally save a cropped copy)")
    pt.add_argument("keypoints", help="raw keypoints .npz covering the whole clip")
    pt.add_argument("--video", help="the clip, needed for --save and -o")
    pt.add_argument("--start", type=int, help="set the first frame yourself")
    pt.add_argument("--end", type=int, help="set the end frame (exclusive) yourself")
    pt.add_argument("--save", action="store_true", help="remember this window for the demo and label tool")
    pt.add_argument("-o", "--output", help="write a cropped mp4 copy here (re-encoded)")
    pt.set_defaults(func=_cmd_trim)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
