"""Tests for src/heatmap.py (density accumulation + homography math)."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import heatmap  # noqa: E402


def test_accumulate_density_counts_in_right_cell():
    # Single point near top-left should land in cell (0,0).
    d = heatmap.accumulate_density([(5, 5)], width=160, height=160, cell=16)
    assert d.shape == (10, 10)
    assert d[0, 0] == 1
    assert d.sum() == 1


def test_accumulate_ignores_out_of_bounds():
    d = heatmap.accumulate_density([(-1, 5), (5, 5), (999, 5)], 160, 160, cell=16)
    assert d.sum() == 1


def test_render_heatmap_shape_and_empty():
    empty = np.zeros((10, 10))
    img = heatmap.render_heatmap(empty, 160, 120)
    assert img.shape == (120, 160, 3)
    d = np.zeros((10, 10)); d[0, 0] = 5
    img2 = heatmap.render_heatmap(d, 160, 120)
    assert img2.shape == (120, 160, 3)


def test_homography_maps_corners_to_pitch():
    corners = [(10, 10), (110, 12), (120, 80), (5, 78)]  # TL TR BR BL
    H, (pw, ph) = heatmap.pitch_homography(corners)
    warped = heatmap.warp_points(corners, H)
    expected = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    assert np.allclose(warped, expected, atol=1e-2)


def test_warp_points_empty():
    H, _ = heatmap.pitch_homography([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert heatmap.warp_points([], H).shape == (0, 2)


def test_draw_pitch_dimensions():
    pitch = heatmap.draw_pitch(1050, 680)
    assert pitch.shape == (680, 1050, 3)
