"""Tests for src/pitch.py (pitch ROI masking).

Uses a SYNTHETIC frame: a green rectangle (the "pitch") on a non-green
background (the "stands"). This validates the masking geometry only, not
real-world field segmentation accuracy.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pitch  # noqa: E402


@pytest.fixture
def green_frame():
    """720x1280 BGR frame: gray background, a green pitch rectangle in the middle.

    Pitch occupies x in [300,980], y in [200,560]. BGR green = (0,180,0).
    """
    h, w = 720, 1280
    frame = np.full((h, w, 3), (60, 60, 60), dtype=np.uint8)  # gray stands
    frame[200:560, 300:980] = (0, 180, 0)  # green pitch
    return frame, (300, 200, 980, 560)


def test_mask_covers_pitch_region(green_frame):
    frame, (px1, py1, px2, py2) = green_frame
    mask = pitch.build_pitch_mask(frame, dilate_frac=0.0)
    # A point well inside the green rectangle must be in the mask.
    assert mask[(py1 + py2) // 2, (px1 + px2) // 2] > 0
    # A point in the gray background (top-left corner) must be outside.
    assert mask[20, 20] == 0


def test_feet_on_pitch_true_for_player_on_grass(green_frame):
    frame, _ = green_frame
    mask = pitch.build_pitch_mask(frame, dilate_frac=0.0)
    # A box whose feet (bottom-center) are inside the green area.
    assert pitch.feet_on_pitch(mask, 600, 400, 640, 500) is True


def test_feet_off_pitch_false_for_crowd(green_frame):
    frame, _ = green_frame
    mask = pitch.build_pitch_mask(frame, dilate_frac=0.0)
    # A box up in the "stands" (feet at y~100, above the pitch).
    assert pitch.feet_on_pitch(mask, 600, 40, 640, 120) is False


def test_empty_mask_rejects_all():
    empty = np.zeros((100, 100), dtype=np.uint8)
    assert pitch.feet_on_pitch(empty, 10, 10, 20, 50) is False


def test_no_green_returns_empty_mask():
    frame = np.full((200, 200, 3), (50, 50, 50), dtype=np.uint8)  # no green
    mask = pitch.build_pitch_mask(frame)
    assert mask.shape == (200, 200)
    assert not mask.any()


def test_dilation_extends_mask(green_frame):
    frame, (px1, py1, px2, py2) = green_frame
    tight = pitch.build_pitch_mask(frame, dilate_frac=0.0)
    wide = pitch.build_pitch_mask(frame, dilate_frac=0.05)
    # Dilated mask must cover at least as many pixels as the tight one.
    assert int(wide.sum()) >= int(tight.sum())
    # A point just outside the tight edge should be inside the dilated mask.
    assert wide[py2 + 5, (px1 + px2) // 2] > 0
