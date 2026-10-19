"""Team classification by jersey colour.

Idea: each tracked person's shirt has a dominant colour. Sample that colour
from the torso region of their detections, take a robust per-track median, then
cluster the tracks into groups with k-means. The two largest groups are treated
as the two teams; the rest ("other") are typically goalkeepers, referees and
sideline staff whose colours differ from both outfield kits.

Honesty / limits:
- These are COLOUR CLUSTERS, not verified club identities. We never claim a
  cluster is a specific club; "Team 1 / Team 2" are just the two biggest colour
  groups, reported with their representative colour so you can see which is which.
- It can confuse a goalkeeper or referee with a team if their kit colour is
  close, and it assumes two visually distinct outfield kits in view.
- White/near-black kits have unstable hue; we cluster in BGR which is more
  robust for that, but strong shadows/lighting still cause errors.
"""

from __future__ import annotations

import numpy as np
import cv2

# Pitch green is excluded when sampling shirt colour (HSV, OpenCV hue 0-179).
LOWER_GREEN = (35, 30, 30)
UPPER_GREEN = (90, 255, 255)


def torso_region(x1, y1, x2, y2):
    """Return a (tx1, ty1, tx2, ty2) torso box: upper-central part of a person box.

    Vertical: 15%-55% down the box (shirt, below head, above shorts).
    Horizontal: central 60% (avoids arms/background at the sides).
    """
    w = x2 - x1
    h = y2 - y1
    tx1 = int(x1 + 0.20 * w)
    tx2 = int(x2 - 0.20 * w)
    ty1 = int(y1 + 0.15 * h)
    ty2 = int(y1 + 0.55 * h)
    return tx1, ty1, tx2, ty2


def dominant_color(crop_bgr, min_pixels: int = 15):
    """Return the median BGR colour of a torso crop, excluding pitch-green and
    very dark pixels. Returns None if too little usable colour remains.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 2 or w < 2:
        return None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    # Very dark pixels (shadow, black shorts bleed) are unreliable.
    dark = hsv[:, :, 2] < 35
    bad = (green > 0) | dark
    good = ~bad

    if int(good.sum()) < min_pixels:
        return None
    pixels = crop_bgr[good].reshape(-1, 3).astype(np.float32)
    med = np.median(pixels, axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def cluster_tracks(track_colors: dict, k: int = 3, seed: int = 0):
    """Cluster per-track BGR colours into teams with k-means.

    ``track_colors`` maps track_id -> (b, g, r). Returns
    ``(track_team, team_info)`` where track_team maps track_id -> label string
    ("Team 1", "Team 2", "Other 1", ...), and team_info maps label ->
    {"color": (b,g,r), "count": n}. The two largest clusters become Team 1/2.
    """
    ids = [tid for tid, c in track_colors.items() if c is not None]
    if not ids:
        return {}, {}

    data = np.array([track_colors[t] for t in ids], dtype=np.float32)
    k_eff = int(min(k, len(ids)))
    if k_eff < 1:
        return {}, {}

    if k_eff == 1:
        labels = np.zeros(len(ids), dtype=np.int32)
        centers = data.mean(axis=0, keepdims=True)
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1.0)
        # Fixed seed for reproducibility.
        cv2.setRNGSeed(seed)
        _compact, labels, centers = cv2.kmeans(
            data, k_eff, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )
        labels = labels.flatten()

    # Rank clusters by membership; two biggest are the teams.
    counts = np.bincount(labels, minlength=k_eff)
    order = list(np.argsort(-counts))
    cluster_label = {}
    other_n = 0
    for rank, cl in enumerate(order):
        if rank == 0:
            cluster_label[cl] = "Team 1"
        elif rank == 1:
            cluster_label[cl] = "Team 2"
        else:
            other_n += 1
            cluster_label[cl] = f"Other {other_n}"

    track_team = {t: cluster_label[int(labels[i])] for i, t in enumerate(ids)}
    team_info = {}
    for cl in range(k_eff):
        lbl = cluster_label[cl]
        team_info[lbl] = {
            "color": (float(centers[cl][0]), float(centers[cl][1]), float(centers[cl][2])),
            "count": int(counts[cl]),
        }
    return track_team, team_info


def bgr_to_hex(bgr) -> str:
    """Convert a (b, g, r) tuple to #RRGGBB."""
    b, g, r = (int(max(0, min(255, round(v)))) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"
