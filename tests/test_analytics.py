"""Tests for src/analytics.py (team-aware per-frame stats).

Synthetic data only. Validates the join, per-frame grouping, centroid/spread
math, and the summary side-read. Not a real-world analytics accuracy test.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import analytics  # noqa: E402

DET_COLS = ["frame", "timestamp_seconds", "track_id", "confidence", "x1", "y1", "x2", "y2"]


def _write_csvs(tmp_path, det_rows, team_rows):
    det = pd.DataFrame(det_rows, columns=DET_COLS)
    det_p = tmp_path / "detections.csv"
    det.to_csv(det_p, index=False)
    teams = pd.DataFrame(team_rows, columns=["track_id", "team", "color_hex", "samples"])
    teams_p = tmp_path / "track_teams.csv"
    teams.to_csv(teams_p, index=False)
    return str(det_p), str(teams_p)


def test_load_merged_joins_team_and_drops_bad_rows(tmp_path):
    det_rows = [
        [0, 0.0, 1, 0.9, 0, 0, 10, 20],
        [0, 0.0, 2, 0.9, 100, 0, 110, 20],
        [np.nan, 0.0, 1, 0.9, 0, 0, 10, 20],  # corrupted frame -> dropped
    ]
    team_rows = [[1, "Team 1", "#ff0000", 5], [2, "Team 2", "#ffffff", 5]]
    det_p, teams_p = _write_csvs(tmp_path, det_rows, team_rows)
    merged = analytics.load_merged(det_p, teams_p)
    assert len(merged) == 2
    assert set(merged["team"]) == {"Team 1", "Team 2"}
    # foot point = bottom-center
    r1 = merged[merged["track_id"] == 1].iloc[0]
    assert r1["foot_x"] == 5 and r1["foot_y"] == 20


def test_unknown_team_when_missing_mapping(tmp_path):
    det_rows = [[0, 0.0, 9, 0.9, 0, 0, 10, 20]]
    team_rows = [[1, "Team 1", "#ff0000", 5]]  # track 9 not mapped
    det_p, teams_p = _write_csvs(tmp_path, det_rows, team_rows)
    merged = analytics.load_merged(det_p, teams_p)
    assert merged.iloc[0]["team"] == "Unknown"


def test_per_frame_team_stats_counts_and_centroid(tmp_path):
    det_rows = [
        [0, 0.0, 1, 0.9, 0, 0, 10, 20],      # team1 foot (5,20)
        [0, 0.0, 2, 0.9, 20, 0, 30, 40],     # team1 foot (25,40)
        [0, 0.0, 3, 0.9, 100, 0, 110, 20],   # team2 foot (105,20)
    ]
    team_rows = [[1, "Team 1", "#f00", 5], [2, "Team 1", "#f00", 5], [3, "Team 2", "#fff", 5]]
    det_p, teams_p = _write_csvs(tmp_path, det_rows, team_rows)
    merged = analytics.load_merged(det_p, teams_p)
    pf = analytics.per_frame_team_stats(merged)
    t1 = pf[(pf["frame"] == 0) & (pf["team"] == "Team 1")].iloc[0]
    assert t1["n_players"] == 2
    assert t1["centroid_x"] == 15.0   # (5+25)/2
    assert t1["centroid_y"] == 30.0   # (20+40)/2
    t2 = pf[(pf["frame"] == 0) & (pf["team"] == "Team 2")].iloc[0]
    assert t2["n_players"] == 1
    assert t2["spread"] == 0.0


def test_summarize_side_read(tmp_path):
    det_rows = [
        [0, 0.0, 1, 0.9, 0, 0, 20, 20],      # team1 foot x=10 (left)
        [0, 0.0, 2, 0.9, 960, 0, 1000, 20],  # team2 foot x=980 (right)
    ]
    team_rows = [[1, "Team 1", "#f00", 5], [2, "Team 2", "#fff", 5]]
    det_p, teams_p = _write_csvs(tmp_path, det_rows, team_rows)
    _, summary = analytics.generate_analytics(det_p, teams_p, str(tmp_path / "out.csv"), frame_width=1000)
    assert summary["Team 1"]["side"] == "left"
    assert summary["Team 2"]["side"] == "right"


def test_empty_detections_safe(tmp_path):
    det_p, teams_p = _write_csvs(tmp_path, [], [[1, "Team 1", "#f00", 5]])
    merged = analytics.load_merged(det_p, teams_p)
    pf = analytics.per_frame_team_stats(merged)
    assert pf.empty
    assert analytics.summarize(pf) == {}
