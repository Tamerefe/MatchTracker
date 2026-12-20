"""Per-team position heatmaps.

Two modes:

1. IMAGE-SPACE (default, always available): accumulate each team's foot
   positions (bottom-centre of the box) into a 2-D density over the video
   frame, blur, colour-map, and blend over a representative frame. This shows
   where each team tended to appear ON SCREEN.

   Honesty: on a panning/zooming camera the same pitch spot maps to different
   pixels over time, so an image-space heatmap mixes player movement with
   camera movement. It is informative for a mostly-static wide shot and should
   be read as "on-screen density", not an absolute pitch heatmap.

2. TOP-DOWN (optional, needs calibration): given four image points that mark
   the pitch corners in a representative frame, a homography maps foot
   positions onto a top-down pitch rectangle for a true pitch-space heatmap.

   Honesty: a single homography is only valid for the camera pose it was
   calibrated on; a broadcast that pans/zooms needs per-frame homography
   (auto pitch-line calibration) for this to be correct across the whole clip.
   This is a documented, future enhancement; the static version is provided for
   segments where the camera holds still.
"""

from __future__ import annotations

import numpy as np
import cv2

# A standard pitch rendered at 10 px/m (105 x 68 m -> 1050 x 680 px).
PITCH_W_M, PITCH_H_M = 105, 68
PX_PER_M = 10


def accumulate_density(points, width, height, cell=16):
    """2-D histogram of (x, y) points over a width x height frame.

    ``cell`` is the bin size in pixels. Returns a float array of shape
    (height//cell, width//cell).
    """
    gw = max(1, width // cell)
    gh = max(1, height // cell)
    density = np.zeros((gh, gw), dtype=np.float64)
    for x, y in points:
        if 0 <= x < width and 0 <= y < height:
            gx = min(int(x / width * gw), gw - 1)
            gy = min(int(y / height * gh), gh - 1)
            density[gy, gx] += 1.0
    return density


def render_heatmap(density, out_w, out_h, base_frame=None, alpha=0.7):
    """Colour-map a density grid to an out_w x out_h BGR image.

    If ``base_frame`` (BGR, out_h x out_w) is given, the heatmap is blended over
    it. Empty density returns the base frame (or a black image).
    """
    if density.max() <= 0:
        if base_frame is not None:
            return base_frame.copy()
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # sqrt boost so moderate-density zones are visible while empty cells stay 0.
    boosted = np.sqrt(density / density.max())
    norm = (boosted * 255.0).astype(np.uint8)
    big = cv2.resize(norm, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), sigmaX=max(out_w, out_h) / 100.0)
    colored = cv2.applyColorMap(big, cv2.COLORMAP_JET)
    if base_frame is None:
        return colored
    # Density-weighted alpha so empty areas show the base frame unchanged and
    # only populated areas get colour (avoids a flat blue tint everywhere).
    mask = (big.astype(np.float32) / 255.0 * alpha)[:, :, None]
    blended = colored.astype(np.float32) * mask + base_frame.astype(np.float32) * (1 - mask)
    return blended.astype(np.uint8)


def pitch_homography(image_corners):
    """Homography mapping 4 image pitch-corners to a top-down pitch rectangle.

    ``image_corners`` are 4 (x, y) points in the order
    [top-left, top-right, bottom-right, bottom-left] of the pitch in the image.
    Returns (H, (pitch_w_px, pitch_h_px)).
    """
    pw, ph = PITCH_W_M * PX_PER_M, PITCH_H_M * PX_PER_M
    src = np.array(image_corners, dtype=np.float32)
    dst = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return H, (pw, ph)


def warp_points(points, H):
    """Apply homography H to a list/array of (x, y) points -> Nx2 array."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    warped = cv2.perspectiveTransform(pts, H)
    return warped.reshape(-1, 2)


def draw_pitch(pw, ph):
    """Return a green top-down pitch image (pw x ph) with basic markings."""
    img = np.full((ph, pw, 3), (40, 120, 40), dtype=np.uint8)
    white = (255, 255, 255)
    cv2.rectangle(img, (2, 2), (pw - 3, ph - 3), white, 2)
    cv2.line(img, (pw // 2, 2), (pw // 2, ph - 3), white, 2)
    cv2.circle(img, (pw // 2, ph // 2), int(9.15 * PX_PER_M), white, 2)
    return img
