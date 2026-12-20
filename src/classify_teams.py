"""Assign tracks to teams by jersey colour, as a post-processing step.

Inputs : a video + its detections CSV (from analyze_video.py).
Outputs: outputs/track_teams.csv  (track_id, team, color_hex, samples)
         outputs/annotated_teams.mp4 (boxes coloured by team) [optional]

This runs AFTER tracking; it does not change detection/tracking. It samples
each track's shirt colour from several frames, clusters tracks into teams, and
(optionally) redraws the video with team colours.

Honesty: teams are colour clusters, not verified clubs; see src/teams.py.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

import teams as teams_mod
from detections_io import clean_detections

DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_TEAMS_CSV = os.path.join("outputs", "track_teams.csv")
DEFAULT_TEAMS_VIDEO = os.path.join("outputs", "annotated_teams.mp4")

# Fallback label colours (BGR) only used for drawing the legend text; boxes are
# drawn in each cluster's own representative colour.
LABEL_TEXT = (255, 255, 255)


def detections_by_frame(detections):
    """Group detections as frame_index -> list of (track_id, x1, y1, x2, y2).

    Malformed rows (e.g. NUL/blank cells from a CSV corrupted mid-write) are
    dropped by ``detections_io.clean_detections``; a missing column yields an
    empty mapping rather than an exception.
    """
    by_frame = defaultdict(list)
    try:
        df = clean_detections(detections)
    except ValueError:
        return by_frame
    for row in df.itertuples(index=False):
        by_frame[int(row.frame)].append(
            (int(row.track_id), int(row.x1), int(row.y1), int(row.x2), int(row.y2))
        )
    return by_frame


def sample_track_colors(video_path, detections, max_samples_per_track=40):
    """Read the video once, in order, and collect torso colours per track_id.

    Returns track_id -> list of (b,g,r) samples. The video is read sequentially:
    frames that are not needed are only grab()-ed (advance without converting),
    and only frames with a track still short of samples are fully retrieved.
    Seeking to each frame instead (CAP_PROP_POS_FRAMES) forces an H.264 decode
    from the previous keyframe on every jump, which was ~10x slower on a full
    match.
    """
    by_frame = detections_by_frame(detections)
    samples = defaultdict(list)
    if not by_frame:
        return samples

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    last_frame = max(by_frame)
    fidx = 0
    try:
        while fidx <= last_frame:
            dets = by_frame.get(fidx)
            # Skip a frame once every track in it already has enough samples.
            needed = (
                [d for d in dets if len(samples[d[0]]) < max_samples_per_track]
                if dets else None
            )
            if not needed:
                if not cap.grab():
                    break
                fidx += 1
                continue
            ok, frame = cap.read()
            fidx += 1
            if not ok or frame is None:
                break
            H, W = frame.shape[:2]
            for tid, x1, y1, x2, y2 in needed:
                tx1, ty1, tx2, ty2 = teams_mod.torso_region(x1, y1, x2, y2)
                tx1 = max(0, min(tx1, W - 1)); tx2 = max(0, min(tx2, W))
                ty1 = max(0, min(ty1, H - 1)); ty2 = max(0, min(ty2, H))
                if tx2 <= tx1 or ty2 <= ty1:
                    continue
                color = teams_mod.dominant_color(frame[ty1:ty2, tx1:tx2])
                if color is not None:
                    samples[tid].append(color)
    finally:
        cap.release()
    return samples


def _median_color(sample_list):
    arr = np.array(sample_list, dtype=np.float32)
    med = np.median(arr, axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def classify(video_path, detections_csv, teams_csv, k=3, max_samples=40):
    detections = pd.read_csv(detections_csv)
    if detections.empty:
        raise ValueError("No detections to classify.")

    samples = sample_track_colors(video_path, detections, max_samples)
    track_colors = {tid: _median_color(s) for tid, s in samples.items() if s}
    track_team, team_info = teams_mod.cluster_tracks(track_colors, k=k)

    os.makedirs(os.path.dirname(teams_csv) or ".", exist_ok=True)
    with open(teams_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "team", "color_hex", "samples"])
        for tid in sorted(track_team.keys()):
            w.writerow(
                [tid, track_team[tid], teams_mod.bgr_to_hex(track_colors[tid]), len(samples[tid])]
            )
    return track_team, team_info, track_colors, detections


def draw_team_video(video_path, detections, track_team, team_info, out_path):
    """Redraw the video with each box coloured by its team cluster colour."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    by_frame = detections_by_frame(detections)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = None
    for name in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*name), fps, (W, H))
        if writer.isOpened():
            break
        writer.release()
    if writer is None or not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not open a VideoWriter for the team video.")

    team_color = {lbl: tuple(int(c) for c in info["color"]) for lbl, info in team_info.items()}
    # Only render up to the last frame that has detections, so the team video
    # matches the analysed range (e.g. under --max-frames) instead of re-
    # encoding the entire source clip with no boxes.
    last_frame = max(by_frame) if by_frame else -1
    fidx = 0
    try:
        while fidx <= last_frame:
            ok, frame = cap.read()
            if not ok:
                break
            for tid, x1, y1, x2, y2 in by_frame.get(fidx, []):
                lbl = track_team.get(tid)
                if lbl is None:
                    continue
                col = team_color.get(lbl, (0, 255, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                txt = f"{lbl[:2]} #{tid}"
                cv2.putText(frame, txt, (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
            writer.write(frame)
            fidx += 1
    finally:
        cap.release()
        writer.release()
    return out_path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Cluster tracks into teams by jersey colour.")
    p.add_argument("--video", required=True, help="Source video used for analysis.")
    p.add_argument("--detections", default=DEFAULT_DETECTIONS_CSV)
    p.add_argument("--teams-csv", default=DEFAULT_TEAMS_CSV)
    p.add_argument("--teams-video", default=DEFAULT_TEAMS_VIDEO)
    p.add_argument("--k", type=int, default=3, help="Number of colour clusters (default 3: 2 teams + other).")
    p.add_argument("--max-samples", type=int, default=40, help="Max colour samples per track.")
    p.add_argument("--no-video", action="store_true", help="Skip writing the team-coloured video.")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if not os.path.exists(a.detections):
        print(f"[teams] Detections file not found: {a.detections}. Run analyze_video.py first.")
        return 1
    track_team, team_info, track_colors, detections = classify(
        a.video, a.detections, a.teams_csv, k=a.k, max_samples=a.max_samples
    )
    print(f"[teams] Classified {len(track_team)} tracks into {len(team_info)} colour groups:")
    for lbl in sorted(team_info.keys()):
        info = team_info[lbl]
        print(f"  {lbl:8s} : {info['count']:4d} tracks | colour {teams_mod.bgr_to_hex(info['color'])}")
    print(f"[teams] Wrote {a.teams_csv}")
    if not a.no_video:
        out = draw_team_video(a.video, detections, track_team, team_info, a.teams_video)
        print(f"[teams] Wrote {out}")
    print("[teams] Note: teams are colour clusters, not verified club identities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
