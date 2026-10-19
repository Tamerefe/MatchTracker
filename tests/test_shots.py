"""Tests for src/shots.py (hard-cut detection).

Synthetic frames only: a near-identical pair (a small pan) must NOT be a cut,
and a completely different pair (a hard cut) must be. Validates the decision
logic, not real broadcast cut-detection accuracy.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shots  # noqa: E402


def _solid(color, h=200, w=320):
    return np.full((h, w, 3), color, dtype=np.uint8)


def test_first_frame_is_not_a_cut():
    hist = shots.frame_hsv_hist(_solid((0, 180, 0)))
    assert shots.is_cut(None, hist) is False


def test_identical_frames_not_cut():
    a = shots.frame_hsv_hist(_solid((0, 180, 0)))
    b = shots.frame_hsv_hist(_solid((0, 180, 0)))
    assert shots.is_cut(a, b) is False


def test_small_change_not_cut():
    # A mostly-green frame vs the same with a small patch changed (like a pan
    # revealing a bit more pitch) should stay correlated -> not a cut.
    f1 = _solid((0, 180, 0))
    f2 = _solid((0, 180, 0))
    f2[:, :30] = (0, 170, 10)
    a = shots.frame_hsv_hist(f1)
    b = shots.frame_hsv_hist(f2)
    assert shots.is_cut(a, b) is False


def test_hard_cut_detected():
    # Green pitch -> mostly red crowd close-up: a hard cut.
    a = shots.frame_hsv_hist(_solid((0, 180, 0)))
    b = shots.frame_hsv_hist(_solid((0, 0, 200)))
    assert shots.is_cut(a, b) is True


def test_threshold_is_respected():
    a = shots.frame_hsv_hist(_solid((0, 180, 0)))
    b = shots.frame_hsv_hist(_solid((0, 0, 200)))
    # With threshold 0.0 nothing counts as a cut (corr is never below 0 here
    # by enough), with 1.0 almost everything different does.
    assert shots.is_cut(a, b, threshold=-1.0) is False
    assert shots.is_cut(a, b, threshold=1.0) is True
