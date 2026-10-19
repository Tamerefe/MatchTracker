"""Pitch-region (ROI) masking for football broadcast footage.

Goal: keep only detections whose feet are on the playing field, so that
spectators in the stands and staff on the touchline (coaches, fourth
official, camera crew, stewards) are excluded from detection/tracking.

Method: automatic green-field segmentation. Each frame is thresholded in HSV
for grass-green, the largest green region is taken as the field, and that
region is dilated slightly so players standing on white lines or right at the
sideline are still included. Because it is computed per frame, it adapts to
camera pans and zooms (a static polygon would not).

Honesty / limits:
- This is a color heuristic. It can fail on unusual pitches (worn/brown grass,
  snow, heavy shadow, strong colored floodlighting) -- always validate on your
  footage, and fall back to --roi-mode none if it misbehaves.
- It removes people OFF the grass. A coach/official who steps ONTO the grass,
  or a ball boy on the pitch, will still be detected -- distinguishing those
  from players needs team/role classification, a later stage.
"""

from __future__ import annotations

import cv2
import numpy as np

# HSV range for grass green. OpenCV hue is 0-179.
LOWER_GREEN = (35, 30, 30)
UPPER_GREEN = (90, 255, 255)


def build_pitch_mask(frame, dilate_frac: float = 0.03, work_width: int = 640):
    """Return a uint8 mask (0/255, same H x W as frame) of the playing field.

    Takes the largest connected green region as the field and dilates it by
    ``dilate_frac`` of the frame height so sideline/line-standing players are
    retained. Returns an all-zero mask if no green is found (caller should then
    treat the ROI as empty / skip filtering).

    For speed the segmentation runs on a downscaled copy (``work_width`` px
    wide) and the resulting mask is scaled back up -- field segmentation does
    not need full resolution, and this keeps the per-frame cost small on 1080p.
    """
    H, W = frame.shape[:2]
    if W > work_width:
        scale = work_width / W
        small = cv2.resize(frame, (work_width, max(1, int(H * scale))))
    else:
        small = frame
    sh, sw = small.shape[:2]

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)

    # Close gaps (players, lines, logos on the grass) then remove speckle.
    ksz = max(3, (sw // 80) | 1)  # odd kernel scaled to working size
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_mask = np.zeros((sh, sw), dtype=np.uint8)
    if not contours:
        return np.zeros((H, W), dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(small_mask, [largest], -1, 255, thickness=cv2.FILLED)

    d = max(1, int(sh * dilate_frac))
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    small_mask = cv2.dilate(small_mask, kk)

    if (sh, sw) != (H, W):
        return cv2.resize(small_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    return small_mask


def pitch_contour(mask):
    """Return the largest contour of a mask (for drawing), or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def feet_on_pitch(mask, x1, y1, x2, y2) -> bool:
    """True if the bottom-center (feet) of a box falls inside the pitch mask.

    Feet are used because a person stands at the bottom of their box; this is
    what puts crowd (feet in the stands) outside and players (feet on grass)
    inside. Returns False for an empty mask.
    """
    if mask is None or mask.size == 0 or not mask.any():
        return False
    h, w = mask.shape[:2]
    cx = int((x1 + x2) / 2)
    fy = int(y2)
    cx = min(max(cx, 0), w - 1)
    fy = min(max(fy, 0), h - 1)
    return bool(mask[fy, cx] > 0)
