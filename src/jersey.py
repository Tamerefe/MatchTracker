"""Jersey-number recognition scaffolding.

Reality check first: reading a shirt number needs the number to actually span
enough pixels. On a WIDE broadcast shot players are often only 30-60 px tall,
so the number is ~8-15 px, motion-blurred, and half the time facing away --
effectively unreadable. This module therefore has two honest parts:

1. A **legibility gate** (`assess_legibility`) that measures how tall the number
   region is and reports whether OCR is even worth attempting. On footage where
   players are too small it tells you so instead of emitting garbage.
2. A **backend-agnostic recognizer**: `read_number` takes any OCR callable
   (e.g. an EasyOCR/PaddleOCR reader) so the pipeline works on ZOOMED footage
   without forcing a heavy OCR dependency on everyone. Per-track readings are
   combined by a confidence-weighted majority vote (`aggregate_readings`).

Nothing here claims to identify a specific real player; a recognized number is
a best-effort reading, not verified.
"""

from __future__ import annotations

import re
from collections import defaultdict

# A number region shorter than this (pixels) is treated as not legible. Below
# ~16 px a 1-2 digit number is only a few pixels per stroke -> unreliable.
MIN_NUMBER_REGION_PX = 16

_DIGITS_RE = re.compile(r"\d{1,2}")


def number_region(x1, y1, x2, y2):
    """Return a (nx1, ny1, nx2, ny2) box over the upper back/torso where a shirt
    number usually sits: 18%-48% down the person box, central 55% horizontally.
    """
    w = x2 - x1
    h = y2 - y1
    nx1 = int(x1 + 0.225 * w)
    nx2 = int(x2 - 0.225 * w)
    ny1 = int(y1 + 0.18 * h)
    ny2 = int(y1 + 0.48 * h)
    return nx1, ny1, nx2, ny2


def assess_legibility(box_height_px, min_region_px: int = MIN_NUMBER_REGION_PX):
    """Return (is_legible, region_height_px) for a person box of the given height.

    region_height_px is the estimated number-region height (~30% of the box).
    """
    region_h = 0.30 * box_height_px
    return (region_h >= min_region_px, region_h)


def _clean_reading(text):
    """Extract a plausible 1-2 digit jersey number (1-99) from OCR text, or None."""
    if not text:
        return None
    m = _DIGITS_RE.search(str(text))
    if not m:
        return None
    n = int(m.group())
    if 1 <= n <= 99:
        return n
    return None


def read_number(crop_bgr, reader):
    """Run an OCR ``reader`` on a crop and return (number, confidence) or None.

    ``reader`` is any callable ``crop -> list[(text, confidence)]`` (adapter for
    EasyOCR etc.). If ``reader`` is None, returns None (legibility-only mode).
    """
    if reader is None or crop_bgr is None or crop_bgr.size == 0:
        return None
    try:
        results = reader(crop_bgr)
    except Exception:
        return None
    best = None
    for text, conf in results or []:
        num = _clean_reading(text)
        if num is None:
            continue
        if best is None or conf > best[1]:
            best = (num, float(conf))
    return best


def aggregate_readings(readings):
    """Combine per-track readings into one number by confidence-weighted vote.

    ``readings`` is a list of (number, confidence). Returns
    (number, support, mean_conf) for the winning number, or None if empty.
    ``support`` is how many frames voted for the winner.
    """
    if not readings:
        return None
    weight = defaultdict(float)
    count = defaultdict(int)
    conf_sum = defaultdict(float)
    for num, conf in readings:
        weight[num] += conf
        count[num] += 1
        conf_sum[num] += conf
    best = max(weight, key=weight.get)
    return best, count[best], conf_sum[best] / count[best]
