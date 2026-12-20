"""Experimental red vs white kit possession from the standard eFootball radar."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def markers(mask, min_area, max_area):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [center for (_, _, w, h, area), center in zip(stats[1:], centers[1:])
            if min_area <= area <= max_area and 4 <= w <= 16 and 4 <= h <= 16]


def locate(crop):
    b, g, r = cv2.split(crop.astype(np.int16))
    yellow = (g > 165) & (r > 170) & (b < 100)
    y, x = np.where(yellow)
    if not 25 <= len(x) <= 120:
        return None
    ball = np.array([np.median(x), np.median(y)])
    ring = np.hypot(x-ball[0], y-ball[1])
    if np.count_nonzero((ring > 4) & (ring < 8)) < 22:
        return None
    red = markers((r > 100) & (r-g > 55) & (r-b > 45), 15, 110)
    white = markers((r > 150) & (g > 150) & (b > 125) & (abs(r-g) < 35)
                    & (abs(g-b) < 55), 42, 155)
    if min(len(red), len(white)) < 4:
        return None
    return ball, red, white


def radar(crop):
    found = locate(crop)
    if found is None:
        return None
    ball, _, _ = found
    # The yellow marker obscures player centres. Look for fragments in
    # the surrounding eight pixels, including the red team's cyan cursor.
    cx, cy = map(int, ball)
    ys, xs = np.ogrid[-8:9, -8:9]
    if not (8 <= cx < crop.shape[1]-8 and 8 <= cy < crop.shape[0]-8):
        return None
    local = crop[cy-8:cy+9, cx-8:cx+9][xs*xs+ys*ys <= 64]
    b, g, r = local.astype(np.int16).T
    cyan = ((b > 155) & (g > 155) & (r < 130)).sum()
    crimson = ((r-g > 55) & (r-b > 45)).sum()
    pale = ((b > 110) & (g > 150) & (r > 150)).sum()
    side = "unknown"
    if (cyan >= 10 or crimson >= 8) and pale < 35:
        side = "red"
    elif pale >= 20 and cyan < 10 and crimson < 8:
        side = "white"
    return (*ball, crimson, cyan, pale, side)


def scan(video, output):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(video)
    counts = Counter()
    output.mkdir(exist_ok=True, parents=True)
    with (output / "radar.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "video_seconds", "x_px", "y_px", "red_pixels", "cyan_pixels", "white_pixels", "contact"])
        index = -1
        while cap.grab():
            index += 1
            if index % 3:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if frame.shape[:2] != (1080, 1920):
                frame = cv2.resize(frame, (1920, 1080))
            result = radar(frame[865:1040, 820:1100])
            if result:
                writer.writerow([index, round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, 3), *result])
                counts[result[-1]] += 1
    cap.release()
    print(index+1, counts)


def filter_camera(output, width=1920, height=1080):
    """Exclude the radar rectangle without modifying original detections."""
    import pandas as pd
    data = pd.read_csv(output / "possession.csv")
    inside = ((data.ball_cx / width).between(825/1920, 1095/1920)
              & (data.ball_cy / height).between(870/1080, 1032/1080))
    clean = data[~inside]
    clean.to_csv(output / "possession_no_radar.csv", index=False)
    print("Inside radar:", inside.sum())
    print("Before:", data.team.value_counts().to_dict())
    print("After:", clean.team.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--filter-camera", action="store_true",
                        help="Filter an existing possession.csv instead of scanning the radar")
    args = parser.parse_args()
    if args.filter_camera:
        video = cv2.VideoCapture(str(args.video))
        if not video.isOpened():
            raise ValueError(args.video)
        filter_camera(args.output, video.get(cv2.CAP_PROP_FRAME_WIDTH),
                      video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video.release()
    else:
        scan(args.video, args.output)
