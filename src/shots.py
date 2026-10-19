"""Shot-boundary (hard camera cut) detection.

A broadcast clip is many camera shots spliced together. A *pan/zoom* changes
the frame gradually (consecutive frames stay similar); a *hard cut* changes it
abruptly. We flag hard cuts by a sharp drop in the correlation between the
HSV colour histograms of consecutive frames.

This is a diagnostic: it does not fix tracking, but it quantifies how many
cuts a clip contains, which is the main reason track IDs keep climbing (no
tracker maintains identity across a hard cut without re-identification, and
even that is unreliable here). Pans are intentionally NOT counted as cuts --
the BoT-SORT global-motion-compensation tracker handles those.
"""

from __future__ import annotations

import cv2

DEFAULT_CUT_THRESHOLD = 0.5


def frame_hsv_hist(frame, work_width: int = 320, bins=(16, 16)):
    """Return a normalized 2D Hue-Saturation histogram of a (downscaled) frame."""
    h, w = frame.shape[:2]
    if w > work_width:
        scale = work_width / w
        frame = cv2.resize(frame, (work_width, max(1, int(h * scale))))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def is_cut(prev_hist, hist, threshold: float = DEFAULT_CUT_THRESHOLD) -> bool:
    """True if the histogram correlation dropped below ``threshold`` (a hard cut).

    ``prev_hist`` None (first frame) is never a cut. Correlation is 1.0 for
    identical frames and falls toward 0 (or negative) for very different ones;
    gradual pans keep it high, hard cuts send it low.
    """
    if prev_hist is None:
        return False
    corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
    return corr < threshold
