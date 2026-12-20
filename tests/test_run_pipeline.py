"""Tests for src/run_pipeline.py orchestration wiring (no inference).

These confirm argument parsing and output-path construction. The full pipeline
(which runs YOLO) is validated by hand on real footage, not in unit tests.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import run_pipeline  # noqa: E402


def test_build_output_paths_under_dir():
    paths = run_pipeline.build_output_paths(os.path.join("some", "out"))
    assert paths["detections_csv"].endswith(os.path.join("some", "out", "detections.csv"))
    assert paths["teams_video"].endswith(os.path.join("some", "out", "annotated_teams.mp4"))
    # All expected artefacts are present.
    assert set(paths) == {
        "annotated_video", "detections_csv", "stats_csv",
        "teams_csv", "teams_video", "jersey_csv",
        "analytics_csv", "ball_csv", "possession_csv",
    }


def test_arg_defaults():
    a = run_pipeline._parse_args(["--input", "videos/x.mp4"])
    assert a.input == "videos/x.mp4"
    assert a.outputs_dir == "outputs"
    assert a.tracker == "bytetrack"
    assert a.jersey is False
    assert a.no_teams is False


def test_arg_overrides():
    a = run_pipeline._parse_args([
        "--input", "v.mp4", "--tracker", "botsort", "--roi-mode", "green",
        "--conf", "0.4", "--imgsz", "1280", "--jersey", "--no-team-video",
    ])
    assert a.tracker == "botsort"
    assert a.roi_mode == "green"
    assert a.conf == 0.4
    assert a.imgsz == 1280
    assert a.jersey is True
    assert a.no_team_video is True


def test_arg_new_feature_flags():
    a = run_pipeline._parse_args([
        "--input", "v.mp4", "--detect-ball", "--ball-conf", "0.12",
        "--heatmaps", "--no-analytics",
    ])
    assert a.detect_ball is True
    assert a.ball_conf == 0.12
    assert a.heatmaps is True
    assert a.no_analytics is True
