"""Tests for src/detections_io.py (shared detections/team-map loading)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import detections_io  # noqa: E402

COLS = ["frame", "timestamp_seconds", "track_id", "confidence", "x1", "y1", "x2", "y2"]


def test_clean_drops_malformed_rows_and_casts_ints():
    df = pd.DataFrame([
        [0, 0.0, 1, 0.9, 1, 2, 3, 4],
        [np.nan, 0.0, 2, 0.9, 1, 2, 3, 4],     # corrupted frame
        [1, 0.0, "x", 0.9, 1, 2, 3, 4],        # non-numeric track_id
    ], columns=COLS)
    out = detections_io.clean_detections(df)
    assert len(out) == 1
    assert out["frame"].dtype == "int64" and out["track_id"].dtype == "int64"


def test_clean_raises_on_missing_column():
    df = pd.DataFrame([[0, 1]], columns=["frame", "track_id"])
    with pytest.raises(ValueError):
        detections_io.clean_detections(df)


def test_clean_does_not_mutate_input():
    df = pd.DataFrame([[np.nan, 0.0, 1, 0.9, 1, 2, 3, 4]], columns=COLS)
    detections_io.clean_detections(df)
    assert len(df) == 1


def test_load_team_map(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame([[1, "Team 1"], [np.nan, "Team 2"], [3, "Other 1"]],
                 columns=["track_id", "team"]).to_csv(p, index=False)
    assert detections_io.load_team_map(str(p)) == {1: "Team 1", 3: "Other 1"}


def test_load_team_map_missing_or_empty(tmp_path):
    assert detections_io.load_team_map(None) == {}
    assert detections_io.load_team_map(str(tmp_path / "nope.csv")) == {}
    empty = tmp_path / "e.csv"; empty.write_text("")
    assert detections_io.load_team_map(str(empty)) == {}
