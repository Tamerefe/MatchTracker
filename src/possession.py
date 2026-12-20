"""Ball possession estimate by nearest-player proximity.

Given ball detections (ball.csv), person detections (detections.csv) and the
team mapping (track_teams.csv), for each frame where the ball was detected we
find the nearest player and attribute that frame to their team. Possession % is
each team's share of those attributed frames.

Honesty / limits:
- This is a PROXIMITY heuristic ("who is closest to the ball"), not real ball
  possession (no touch/pass detection).
- It is only computed on frames where the ball was actually DETECTED, which on
  a wide broadcast is a small, biased fraction (the ball is tiny and often
  missed/occluded). Treat the percentage as indicative, with its coverage.
- Teams are colour clusters, not verified clubs.
"""

from __future__ import annotations

import argparse
import math
import os

import pandas as pd

from detections_io import clean_detections, load_team_map

DEFAULT_BALL_CSV = os.path.join("outputs", "ball.csv")
DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_TEAMS_CSV = os.path.join("outputs", "track_teams.csv")
DEFAULT_POSSESSION_CSV = os.path.join("outputs", "possession.csv")


def nearest_team(ball_xy, players):
    """Return (team, distance) of the player nearest to ``ball_xy``.

    ``players`` is a list of (team, x, y). Returns (None, inf) if empty.
    """
    bx, by = ball_xy
    best_team, best_d = None, math.inf
    for team, x, y in players:
        d = math.hypot(x - bx, y - by)
        if d < best_d:
            best_team, best_d = team, d
    return best_team, best_d


def compute_possession(ball_df, det_df, team_map, team_only=True):
    """Return (per_frame_df, summary).

    per_frame_df: frame, ball_cx, ball_cy, nearest_track, team, dist.
    summary: {"frames_with_ball": n, "attributed": m, team: pct, ...}.

    ``team_only`` (default True) excludes "Other"/"Unknown" tracks (referees,
    goalkeepers, sideline staff) when picking the nearest player. The referee in
    particular shadows the ball, so including them attributes most possession to
    the officials rather than to a team.
    """
    cols = ["frame", "ball_cx", "ball_cy", "nearest_track", "team", "dist"]
    if ball_df is None or ball_df.empty:
        return pd.DataFrame(columns=cols), {"frames_with_ball": 0, "attributed": 0}

    def _is_team(label):
        return isinstance(label, str) and label.startswith("Team")

    det = clean_detections(det_df)
    det["cx"] = (det["x1"] + det["x2"]) / 2.0
    det["cy"] = (det["y1"] + det["y2"]) / 2.0
    det["team"] = det["track_id"].map(team_map).fillna("Unknown")
    if team_only:
        det = det[det["team"].apply(_is_team)]
    players_by_frame = {
        int(f): [(r.team, r.cx, r.cy, int(r.track_id)) for r in g.itertuples(index=False)]
        for f, g in det.groupby("frame")
    }

    rows = []
    for b in ball_df.itertuples(index=False):
        frame = int(b.frame)
        players = players_by_frame.get(frame, [])
        best_team, best_tid, best_d = None, None, math.inf
        for team, x, y, tid in players:
            d = math.hypot(x - b.cx, y - b.cy)
            if d < best_d:
                best_team, best_tid, best_d = team, tid, d
        if best_team is None:
            continue
        rows.append(
            {
                "frame": frame,
                "ball_cx": int(b.cx),
                "ball_cy": int(b.cy),
                "nearest_track": best_tid,
                "team": best_team,
                "dist": round(float(best_d), 1),
            }
        )

    per_frame = pd.DataFrame(rows, columns=cols)
    summary = {"frames_with_ball": int(len(ball_df)), "attributed": int(len(per_frame))}
    if not per_frame.empty:
        counts = per_frame["team"].value_counts()
        total = int(counts.sum())
        for team, c in counts.items():
            summary[team] = round(100.0 * c / total, 1)
    return per_frame, summary


def generate_possession(
    ball_csv=DEFAULT_BALL_CSV,
    detections_csv=DEFAULT_DETECTIONS_CSV,
    teams_csv=DEFAULT_TEAMS_CSV,
    output_csv=DEFAULT_POSSESSION_CSV,
):
    ball_df = pd.read_csv(ball_csv) if os.path.exists(ball_csv) and os.path.getsize(ball_csv) else pd.DataFrame()
    det_df = pd.read_csv(detections_csv)
    team_map = load_team_map(teams_csv)
    per_frame, summary = compute_possession(ball_df, det_df, team_map)
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    per_frame.to_csv(output_csv, index=False)
    return per_frame, summary


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Ball-possession estimate (nearest-player proximity).")
    p.add_argument("--ball", default=DEFAULT_BALL_CSV)
    p.add_argument("--detections", default=DEFAULT_DETECTIONS_CSV)
    p.add_argument("--teams", default=DEFAULT_TEAMS_CSV)
    p.add_argument("--output", default=DEFAULT_POSSESSION_CSV)
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if not os.path.exists(a.ball) or os.path.getsize(a.ball) == 0:
        print(f"[possession] No ball detections at {a.ball}. "
              "Run analyze_video.py with --detect-ball first.")
        return 1
    per_frame, summary = generate_possession(a.ball, a.detections, a.teams, a.output)
    print("=== Possession (proximity heuristic) ===")
    print(f"  Frames with a detected ball : {summary['frames_with_ball']}")
    print(f"  Attributed to a team        : {summary['attributed']}")
    for team in sorted(k for k in summary if k not in ("frames_with_ball", "attributed")):
        print(f"    {team:10s}: {summary[team]}%")
    print(f"[possession] Wrote {a.output}")
    print("[possession] Note: proximity-based, only over frames where the ball was "
          "detected (a small, biased sample on wide footage); not true possession.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
