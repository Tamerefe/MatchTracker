"""Tests for src/jersey.py (jersey-number scaffolding).

Validates region geometry, the legibility gate, reading cleanup, the
confidence-weighted vote, and a stub OCR backend. No real OCR is exercised --
these confirm the pipeline logic, not recognition accuracy.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jersey  # noqa: E402


def test_number_region_upper_back_inside():
    nx1, ny1, nx2, ny2 = jersey.number_region(0, 0, 100, 200)
    assert 0 <= nx1 < nx2 <= 100
    assert 0 <= ny1 < ny2 <= 200
    # Region is in the upper portion of the body box.
    assert ny2 <= 0.5 * 200


def test_legibility_small_box_rejected():
    ok, region = jersey.assess_legibility(40)  # 40px player -> ~12px region
    assert ok is False
    assert region < jersey.MIN_NUMBER_REGION_PX


def test_legibility_large_box_accepted():
    ok, region = jersey.assess_legibility(200)  # 200px player -> ~60px region
    assert ok is True
    assert region >= jersey.MIN_NUMBER_REGION_PX


def test_clean_reading():
    assert jersey._clean_reading("10") == 10
    assert jersey._clean_reading("No. 7") == 7
    assert jersey._clean_reading("0") is None       # 0 not a valid shirt number
    assert jersey._clean_reading("123") == 12        # first 1-2 digits
    assert jersey._clean_reading("abc") is None
    assert jersey._clean_reading("") is None


def test_read_number_with_stub_reader():
    crop = np.zeros((40, 20, 3), dtype=np.uint8)

    def stub(_crop):
        return [("7", 0.9), ("x", 0.1)]

    assert jersey.read_number(crop, stub) == (7, 0.9)


def test_read_number_no_reader_returns_none():
    crop = np.zeros((40, 20, 3), dtype=np.uint8)
    assert jersey.read_number(crop, None) is None


def test_read_number_reader_raises_is_safe():
    crop = np.zeros((40, 20, 3), dtype=np.uint8)

    def boom(_crop):
        raise RuntimeError("ocr failed")

    assert jersey.read_number(crop, boom) is None


def test_aggregate_readings_majority_vote():
    readings = [(10, 0.8), (10, 0.7), (7, 0.9)]
    num, support, mean_conf = jersey.aggregate_readings(readings)
    assert num == 10          # 10 has more total weight (1.5) than 7 (0.9)
    assert support == 2
    assert abs(mean_conf - 0.75) < 1e-6


def test_aggregate_empty():
    assert jersey.aggregate_readings([]) is None
