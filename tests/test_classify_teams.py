"""Tests for src/classify_teams.py video rendering bounds.

Validates that the team-coloured video only covers the analysed frame range
(a regression guard for the bug where it re-encoded the whole source clip).
Uses a synthetic clip + synthetic detections; no YOLO.
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import classify_teams  # noqa: E402

COLUMNS = ["frame", "timestamp_seconds", "track_id", "confidence", "x1", "y1", "x2", "y2"]


def _make_video(path, n_frames, w=64, h=48, fps=10.0):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for _ in range(n_frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()


def test_detections_by_frame_drops_malformed_rows():
    # A corrupted CSV can leave NaN cells; those rows must be skipped, not crash.
    rows = [
        [0, 0.0, 1, 0.9, 5, 5, 15, 35],      # good
        [np.nan, 37.4, 96, 0.76, 572, 384, 597, 436],  # NaN frame (corruption)
        [2, 0.2, np.nan, 0.9, 7, 5, 17, 35],  # NaN track_id
        [3, 0.3, 4, 0.9, np.nan, 5, 17, 35],  # NaN x1
    ]
    df = pd.DataFrame(rows, columns=COLUMNS)
    by_frame = classify_teams.detections_by_frame(df)
    # Only the one fully-valid row (frame 0) survives.
    assert set(by_frame.keys()) == {0}
    assert by_frame[0] == [(1, 5, 5, 15, 35)]


def test_team_video_bounded_to_detection_range(tmp_path):
    # Source clip is 10 frames, but detections only exist on frames 0-2.
    video = str(tmp_path / "src.mp4")
    _make_video(video, n_frames=10)

    rows = [
        [0, 0.0, 1, 0.9, 5, 5, 15, 35],
        [1, 0.1, 1, 0.9, 6, 5, 16, 35],
        [2, 0.2, 1, 0.9, 7, 5, 17, 35],
    ]
    detections = pd.DataFrame(rows, columns=COLUMNS)
    track_team = {1: "Team 1"}
    team_info = {"Team 1": {"color": (0.0, 0.0, 255.0), "count": 1}}

    out = str(tmp_path / "teams.mp4")
    classify_teams.draw_team_video(video, detections, track_team, team_info, out)

    cap = cv2.VideoCapture(out)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # Should render frames 0..2 (3 frames), not the full 10-frame source.
    assert n == 3, f"expected 3 frames, got {n}"
