"""Team-aware analytics derived from detections + team labels.

Given the detections CSV (from analyze_video) and the track->team mapping
(from classify_teams), this computes per-frame, per-team summaries:

- player count on screen
- centroid of the team's foot positions (image coordinates)
- spread (mean distance of players from the centroid)
- horizontal position (mean x, and which side of the frame it occupies)

Honesty / limits:
- Positions are IMAGE coordinates (pixels), NOT pitch coordinates. On a
  panning/zooming broadcast the same pitch location maps to different pixels
  over time, so these describe on-screen geometry, not absolute pitch position.
  A true pitch-space analysis needs per-frame homography (see heatmap.py notes).
- "Team" is a colour cluster, not a verified club; counts are of tracked
  detections, which can include fragments and the occasional non-player.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from detections_io import load_team_map, read_detections

DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_TEAMS_CSV = os.path.join("outputs", "track_teams.csv")
DEFAULT_ANALYTICS_CSV = os.path.join("outputs", "team_analytics.csv")

def load_merged(detections_csv: str, teams_csv: str) -> pd.DataFrame:
    """Load detections joined with team labels; drop malformed rows.

    Returns a DataFrame with columns frame, track_id, team, foot_x, foot_y.
    Rows with non-numeric required fields (e.g. from a corrupted CSV) are
    dropped. Rows whose track has no team label get team = "Unknown".
    """
    det = read_detections(detections_csv)
    det["foot_x"] = (det["x1"] + det["x2"]) / 2.0
    det["foot_y"] = det["y2"].astype(float)
    det["team"] = det["track_id"].map(load_team_map(teams_csv)).fillna("Unknown")
    return det[["frame", "track_id", "team", "foot_x", "foot_y"]]


def per_frame_team_stats(merged: pd.DataFrame) -> pd.DataFrame:
    """Per (frame, team): n_players, centroid, spread, horizontal position.

    Returns columns: frame, team, n_players, centroid_x, centroid_y, spread,
    mean_x. Empty input -> empty frame with those columns.
    """
    cols = ["frame", "team", "n_players", "centroid_x", "centroid_y", "spread", "mean_x"]
    if merged is None or merged.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for (frame, team), g in merged.groupby(["frame", "team"]):
        cx = g["foot_x"].mean()
        cy = g["foot_y"].mean()
        spread = float(np.sqrt(((g["foot_x"] - cx) ** 2 + (g["foot_y"] - cy) ** 2).mean()))
        rows.append(
            {
                "frame": int(frame),
                "team": team,
                "n_players": int(len(g)),
                "centroid_x": round(float(cx), 1),
                "centroid_y": round(float(cy), 1),
                "spread": round(spread, 1),
                "mean_x": round(float(g["foot_x"].mean()), 1),
            }
        )
    return pd.DataFrame(rows, columns=cols).sort_values(["frame", "team"]).reset_index(drop=True)


def summarize(per_frame: pd.DataFrame, frame_width: int | None = None) -> dict:
    """Overall per-team averages across all frames.

    Returns {team: {avg_players, avg_spread, avg_mean_x, side}}. ``side`` is a
    rough left/right/centre read from mean_x vs frame_width (omitted if width
    is unknown).
    """
    if per_frame is None or per_frame.empty:
        return {}
    out = {}
    for team, g in per_frame.groupby("team"):
        info = {
            "avg_players": round(float(g["n_players"].mean()), 1),
            "avg_spread": round(float(g["spread"].mean()), 1),
            "avg_mean_x": round(float(g["mean_x"].mean()), 1),
            "frames_present": int(g["frame"].nunique()),
        }
        if frame_width:
            frac = info["avg_mean_x"] / frame_width
            info["side"] = "left" if frac < 0.42 else "right" if frac > 0.58 else "centre"
        out[team] = info
    return out


def generate_analytics(
    detections_csv: str = DEFAULT_DETECTIONS_CSV,
    teams_csv: str = DEFAULT_TEAMS_CSV,
    output_csv: str = DEFAULT_ANALYTICS_CSV,
    frame_width: int | None = None,
):
    merged = load_merged(detections_csv, teams_csv)
    per_frame = per_frame_team_stats(merged)
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    per_frame.to_csv(output_csv, index=False)
    return per_frame, summarize(per_frame, frame_width)


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Team-aware per-frame analytics.")
    p.add_argument("--detections", default=DEFAULT_DETECTIONS_CSV)
    p.add_argument("--teams", default=DEFAULT_TEAMS_CSV)
    p.add_argument("--output", default=DEFAULT_ANALYTICS_CSV)
    p.add_argument("--frame-width", type=int, default=None, help="Frame width for left/right side read.")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if not os.path.exists(a.detections):
        print(f"[analytics] Detections not found: {a.detections}. Run analyze_video.py first.")
        return 1
    per_frame, summary = generate_analytics(a.detections, a.teams, a.output, a.frame_width)
    print(f"[analytics] Wrote {a.output} ({len(per_frame)} frame-team rows)")
    print("=== Per-team averages ===")
    for team in sorted(summary):
        info = summary[team]
        side = f" | side: {info['side']}" if "side" in info else ""
        print(f"  {team:10s}: avg {info['avg_players']:.1f} players/frame | "
              f"spread {info['avg_spread']:.0f}px | in {info['frames_present']} frames{side}")
    print("[analytics] Note: image-space positions (camera pans not corrected); "
          "teams are colour clusters, not clubs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
