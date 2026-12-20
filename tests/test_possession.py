"""Tests for src/possession.py (nearest-player proximity possession)."""

from __future__ import annotations

import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import possession  # noqa: E402

DET_COLS = ["frame", "timestamp_seconds", "track_id", "confidence", "x1", "y1", "x2", "y2"]
BALL_COLS = ["frame", "timestamp_seconds", "confidence", "cx", "cy", "x1", "y1", "x2", "y2"]


def test_nearest_team_picks_closest():
    players = [("Team 1", 0, 0), ("Team 2", 100, 100)]
    team, d = possession.nearest_team((90, 90), players)
    assert team == "Team 2"
    assert math.isclose(d, math.hypot(10, 10))


def test_nearest_team_empty():
    team, d = possession.nearest_team((5, 5), [])
    assert team is None and d == math.inf


def test_compute_possession_attribution():
    # Frame 0: ball near a Team 1 player. Frame 1: ball near a Team 2 player.
    det = pd.DataFrame([
        [0, 0.0, 1, 0.9, 0, 0, 20, 40],      # team1 center (10,20)
        [0, 0.0, 2, 0.9, 200, 0, 220, 40],   # team2 center (210,20)
        [1, 0.04, 1, 0.9, 0, 0, 20, 40],
        [1, 0.04, 2, 0.9, 200, 0, 220, 40],
    ], columns=DET_COLS)
    ball = pd.DataFrame([
        [0, 0.0, 0.5, 12, 20, 10, 18, 14, 22],    # near team1
        [1, 0.04, 0.5, 205, 20, 203, 18, 207, 22],  # near team2
    ], columns=BALL_COLS)
    team_map = {1: "Team 1", 2: "Team 2"}
    per_frame, summary = possession.compute_possession(ball, det, team_map)
    assert summary["frames_with_ball"] == 2
    assert summary["attributed"] == 2
    assert summary["Team 1"] == 50.0
    assert summary["Team 2"] == 50.0
    assert list(per_frame[per_frame["frame"] == 0]["team"]) == ["Team 1"]


def test_compute_possession_no_ball():
    det = pd.DataFrame([[0, 0.0, 1, 0.9, 0, 0, 20, 40]], columns=DET_COLS)
    per_frame, summary = possession.compute_possession(pd.DataFrame(columns=BALL_COLS), det, {1: "Team 1"})
    assert per_frame.empty
    assert summary["frames_with_ball"] == 0


def test_compute_possession_skips_ball_frame_with_no_players():
    det = pd.DataFrame([[5, 0.2, 1, 0.9, 0, 0, 20, 40]], columns=DET_COLS)
    ball = pd.DataFrame([[0, 0.0, 0.5, 12, 20, 10, 18, 14, 22]], columns=BALL_COLS)  # frame 0 has no players
    per_frame, summary = possession.compute_possession(ball, det, {1: "Team 1"})
    assert summary["frames_with_ball"] == 1
    assert summary["attributed"] == 0
