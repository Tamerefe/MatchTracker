"""Tests for the static-ball false-positive filter in analyze_video."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import analyze_video  # noqa: E402  (ultralytics is imported lazily, so this is light)


def _box_at(cx, cy, s=10):
    return (0.4, cx - s, cy - s, cx + s, cy + s)


def test_static_ball_cluster_dropped():
    # 100 frames all at (714, 1063) -> a static false positive -> all removed.
    bbf = {i: _box_at(714, 1063) for i in range(100)}
    out = analyze_video._drop_static_ball(bbf)
    assert out == {}


def test_moving_ball_kept():
    # Ball moves across the pitch -> nothing dropped.
    bbf = {i: _box_at(100 + i * 10, 400 + (i % 5) * 20) for i in range(100)}
    out = analyze_video._drop_static_ball(bbf)
    assert len(out) == 100


def test_mixed_drops_only_static_cluster():
    bbf = {}
    for i in range(70):  # static FP
        bbf[i] = _box_at(714, 1063)
    for i in range(70, 100):  # real moving ball elsewhere
        bbf[i] = _box_at(300 + (i - 70) * 15, 500)
    out = analyze_video._drop_static_ball(bbf)
    # Static ones gone, moving ones kept.
    assert all(f >= 70 for f in out)
    assert len(out) == 30


def test_empty_input():
    assert analyze_video._drop_static_ball({}) == {}
