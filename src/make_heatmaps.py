"""Generate per-team position heatmaps from a video + detections + teams.

Default: image-space heatmaps blended over a representative frame, one PNG per
team -> outputs/heatmap_<team>.png.

Optional top-down (needs calibration): pass --pitch-corners with the four pitch
corners (top-left top-right bottom-right bottom-left) in image pixels for a
representative frame; produces outputs/heatmap_topdown_<team>.png on a pitch
diagram. See src/heatmap.py for the (important) static-camera caveat.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import analytics
import heatmap as hm

DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_TEAMS_CSV = os.path.join("outputs", "track_teams.csv")
DEFAULT_OUT_DIR = "outputs"


def _safe_name(team: str) -> str:
    return team.lower().replace(" ", "_")


def _representative_frame(video_path, frame_index):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), w, h


def generate(video_path, detections_csv, teams_csv, out_dir, pitch_corners=None):
    merged = analytics.load_merged(detections_csv, teams_csv)
    if merged.empty:
        raise ValueError("No detections to build heatmaps from.")

    mid_frame = int(merged["frame"].median())
    base, W, H = _representative_frame(video_path, mid_frame)
    if W is None:
        raise RuntimeError(f"Could not open video: {video_path}")

    os.makedirs(out_dir, exist_ok=True)
    teams = [t for t in merged["team"].unique() if t != "Unknown"]
    written = []

    # Image-space heatmaps
    for team in teams:
        pts = merged[merged["team"] == team][["foot_x", "foot_y"]].to_numpy()
        density = hm.accumulate_density(pts, W, H)
        img = hm.render_heatmap(density, W, H, base_frame=base)
        p = os.path.join(out_dir, f"heatmap_{_safe_name(team)}.png")
        cv2.imwrite(p, img)
        written.append(p)

    # Optional top-down (static-camera homography)
    if pitch_corners is not None:
        Hmat, (pw, ph) = hm.pitch_homography(pitch_corners)
        for team in teams:
            pts = merged[merged["team"] == team][["foot_x", "foot_y"]].to_numpy()
            warped = hm.warp_points(pts, Hmat)
            density = hm.accumulate_density(warped, pw, ph, cell=14)
            pitch = hm.draw_pitch(pw, ph)
            img = hm.render_heatmap(density, pw, ph, base_frame=pitch, alpha=0.6)
            p = os.path.join(out_dir, f"heatmap_topdown_{_safe_name(team)}.png")
            cv2.imwrite(p, img)
            written.append(p)

    return written


def _parse_corners(s):
    if not s:
        return None
    pts = [tuple(float(v) for v in pair.split(",")) for pair in s.split()]
    if len(pts) != 4:
        raise argparse.ArgumentTypeError("--pitch-corners needs 4 'x,y' points")
    return pts


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Per-team position heatmaps.")
    p.add_argument("--video", required=True)
    p.add_argument("--detections", default=DEFAULT_DETECTIONS_CSV)
    p.add_argument("--teams", default=DEFAULT_TEAMS_CSV)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--pitch-corners", type=_parse_corners, default=None,
                   help="4 'x,y' image points TL TR BR BL for a top-down pitch heatmap.")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if not os.path.exists(a.detections):
        print(f"[heatmap] Detections not found: {a.detections}. Run analyze_video.py first.")
        return 1
    written = generate(a.video, a.detections, a.teams, a.out_dir, a.pitch_corners)
    print(f"[heatmap] Wrote {len(written)} heatmap(s):")
    for p in written:
        print(f"  - {p}")
    print("[heatmap] Note: image-space heatmaps mix player and camera motion; "
          "top-down needs per-frame calibration to be correct across pans.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
