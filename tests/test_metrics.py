"""Tests for src/metrics.py.

All data here is SYNTHETIC. These tests validate the statistics arithmetic and
edge-case handling only. They are NOT a model evaluation and make no claim
about real detection/tracking accuracy on real football video.
"""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import metrics  # noqa: E402


def _df(rows):
    return pd.DataFrame(rows, columns=metrics.DETECTION_COLUMNS)


def test_empty_dataframe_returns_empty_stats():
    stats = metrics.compute_statistics(pd.DataFrame(columns=metrics.DETECTION_COLUMNS))
    assert stats.empty
    assert list(stats.columns) == metrics.STATS_COLUMNS


def test_load_missing_file_returns_empty(tmp_path):
    df = metrics.load_detections(str(tmp_path / "nope.csv"))
    assert df.empty
    assert list(df.columns) == metrics.DETECTION_COLUMNS


def test_load_empty_file_returns_empty(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    df = metrics.load_detections(str(p))
    assert df.empty


def test_basic_statistics():
    rows = [
        # frame, ts, track_id, conf, x1, y1, x2, y2
        [0, 0.0, 1, 0.9, 0, 0, 10, 10],
        [1, 0.1, 1, 0.8, 0, 0, 10, 10],
        [2, 0.2, 1, 0.7, 0, 0, 10, 10],
        [0, 0.0, 2, 0.6, 5, 5, 15, 15],
        [1, 0.1, 2, 0.4, 5, 5, 15, 15],
    ]
    stats = metrics.compute_statistics(_df(rows))

    assert len(stats) == 2
    track1 = stats[stats["track_id"] == 1].iloc[0]
    assert track1["detection_count"] == 3
    assert track1["first_timestamp_seconds"] == pytest.approx(0.0)
    assert track1["last_timestamp_seconds"] == pytest.approx(0.2)
    assert track1["first_to_last_interval_seconds"] == pytest.approx(0.2)
    assert track1["mean_confidence"] == pytest.approx((0.9 + 0.8 + 0.7) / 3)

    track2 = stats[stats["track_id"] == 2].iloc[0]
    assert track2["detection_count"] == 2
    assert track2["mean_confidence"] == pytest.approx((0.6 + 0.4) / 2)


def test_sorted_by_detection_count_desc():
    rows = [
        [0, 0.0, 1, 0.5, 0, 0, 1, 1],
        [0, 0.0, 2, 0.5, 0, 0, 1, 1],
        [1, 0.1, 2, 0.5, 0, 0, 1, 1],
        [2, 0.2, 2, 0.5, 0, 0, 1, 1],
    ]
    stats = metrics.compute_statistics(_df(rows))
    assert list(stats["track_id"]) == [2, 1]


def test_missing_track_ids_excluded_from_per_track_but_counted_overall():
    rows = [
        [0, 0.0, 1, 0.9, 0, 0, 10, 10],
        [1, 0.1, 1, 0.8, 0, 0, 10, 10],
        [2, 0.2, None, 0.5, 0, 0, 10, 10],  # no track id
        [3, 0.3, None, 0.5, 0, 0, 10, 10],  # no track id
    ]
    df = _df(rows)
    stats = metrics.compute_statistics(df)
    summary = metrics.compute_overall_summary(df)

    # Per-track stats only include track 1.
    assert list(stats["track_id"]) == [1]
    assert stats.iloc[0]["detection_count"] == 2

    # Overall counts include the untracked rows.
    assert summary["total_detections"] == 4
    assert summary["detections_without_track_id"] == 2
    assert summary["unique_track_ids"] == 1


def test_all_missing_track_ids_returns_empty_stats():
    rows = [
        [0, 0.0, None, 0.5, 0, 0, 10, 10],
        [1, 0.1, None, 0.5, 0, 0, 10, 10],
    ]
    stats = metrics.compute_statistics(_df(rows))
    assert stats.empty


def test_duplicate_track_id_same_frame_counts_both():
    # Two detections with the same track_id in the same frame (e.g. a tracker
    # glitch / overlapping boxes). Both are counted; nothing crashes.
    rows = [
        [0, 0.0, 7, 0.9, 0, 0, 10, 10],
        [0, 0.0, 7, 0.8, 20, 20, 30, 30],
        [1, 0.1, 7, 0.7, 0, 0, 10, 10],
    ]
    stats = metrics.compute_statistics(_df(rows))
    assert len(stats) == 1
    assert stats.iloc[0]["detection_count"] == 3
    assert stats.iloc[0]["first_to_last_interval_seconds"] == pytest.approx(0.1)


def test_missing_confidence_values_handled():
    rows = [
        [0, 0.0, 1, 0.9, 0, 0, 10, 10],
        [1, 0.1, 1, None, 0, 0, 10, 10],  # missing confidence
    ]
    stats = metrics.compute_statistics(_df(rows))
    # Mean ignores the NaN -> equals the single valid value.
    assert stats.iloc[0]["mean_confidence"] == pytest.approx(0.9)
    assert stats.iloc[0]["detection_count"] == 2


def test_overall_summary_empty():
    summary = metrics.compute_overall_summary(pd.DataFrame(columns=metrics.DETECTION_COLUMNS))
    assert summary["total_detections"] == 0
    assert summary["unique_track_ids"] == 0
    assert summary["mean_confidence"] == 0.0


def test_generate_statistics_writes_expected_path(tmp_path):
    rows = [
        [0, 0.0, 1, 0.9, 0, 0, 10, 10],
        [1, 0.1, 1, 0.8, 0, 0, 10, 10],
    ]
    det_csv = tmp_path / "detections.csv"
    _df(rows).to_csv(det_csv, index=False)
    out_csv = tmp_path / "sub" / "player_statistics.csv"

    stats, summary = metrics.generate_statistics(str(det_csv), str(out_csv))

    assert out_csv.exists()
    reloaded = pd.read_csv(out_csv)
    assert list(reloaded.columns) == metrics.STATS_COLUMNS
    assert summary["total_detections"] == 2
