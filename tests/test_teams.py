"""Tests for src/teams.py (jersey-colour team clustering).

Synthetic colours only. Validates the torso geometry, green/dark exclusion,
and that k-means separates two clearly different kit colours. NOT a real-world
team-classification accuracy test.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import teams  # noqa: E402


def test_torso_region_is_inside_and_upper():
    tx1, ty1, tx2, ty2 = teams.torso_region(100, 100, 200, 300)
    assert 100 <= tx1 < tx2 <= 200
    assert 100 <= ty1 < ty2 <= 300
    # Torso is in the upper half of the box.
    assert ty2 <= 100 + 0.6 * 200


def test_dominant_color_of_red_patch():
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    crop[:, :] = (0, 0, 200)  # BGR red
    col = teams.dominant_color(crop)
    assert col is not None
    b, g, r = col
    assert r > 150 and b < 60 and g < 60


def test_dominant_color_rejects_all_green():
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    crop[:, :] = (0, 180, 0)  # pitch green -> excluded
    assert teams.dominant_color(crop) is None


def test_dominant_color_rejects_too_small():
    assert teams.dominant_color(np.zeros((1, 1, 3), dtype=np.uint8)) is None
    assert teams.dominant_color(None) is None


def test_cluster_separates_two_kits():
    # 5 red tracks, 5 white tracks, 1 yellow (ref/keeper) -> Team1/Team2 + Other.
    track_colors = {}
    for i in range(5):
        track_colors[i] = (10.0, 10.0, 200.0)          # red
    for i in range(5, 10):
        track_colors[i] = (230.0, 230.0, 230.0)        # white
    track_colors[10] = (0.0, 200.0, 200.0)             # yellow

    track_team, team_info = teams.cluster_tracks(track_colors, k=3)
    # Reds should all share a label, whites another, and those differ.
    red_labels = {track_team[i] for i in range(5)}
    white_labels = {track_team[i] for i in range(5, 10)}
    assert len(red_labels) == 1
    assert len(white_labels) == 1
    assert red_labels != white_labels
    # Two biggest clusters are the teams.
    assert {"Team 1", "Team 2"}.issubset(set(team_info.keys()))


def test_cluster_handles_empty():
    track_team, team_info = teams.cluster_tracks({}, k=3)
    assert track_team == {}
    assert team_info == {}


def test_cluster_skips_none_colors():
    track_colors = {1: (0.0, 0.0, 200.0), 2: None, 3: (230.0, 230.0, 230.0)}
    track_team, _ = teams.cluster_tracks(track_colors, k=2)
    assert 2 not in track_team
    assert 1 in track_team and 3 in track_team


def test_bgr_to_hex():
    assert teams.bgr_to_hex((0, 0, 255)) == "#ff0000"   # red
    assert teams.bgr_to_hex((255, 0, 0)) == "#0000ff"   # blue
    assert teams.bgr_to_hex((255, 255, 255)) == "#ffffff"
