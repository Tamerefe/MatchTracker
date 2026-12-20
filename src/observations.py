"""Layer 1. Convert tracking output or eFootball radar to common observations."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from detections_io import load_team_map, read_detections
from football_engine import COLUMNS
from shots import frame_hsv_hist, is_cut


def timeline(video, limit=None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(video)
    width, height, fps = (cap.get(k) for k in (3, 4, 5))
    rows = []
    scene = 0
    prev = None
    while limit is None or len(rows) < limit:
        ok, image = cap.read()
        if not ok:
            break
        hist = frame_hsv_hist(image)
        scene += int(is_cut(prev, hist))
        prev = hist
        rows.append((len(rows), cap.get(cv2.CAP_PROP_POS_MSEC)/1000, scene))
    cap.release()
    time = pd.DataFrame(rows, columns=["frame", "seconds", "scene"])
    if time.empty:
        raise ValueError("No readable frames")
    if (time.seconds.diff() <= 0).any():
        time["seconds"] = time.frame / fps
    return time, width, height


def camera(folder, height, width, game):
    det = read_detections(folder / "detections.csv")
    det["team"] = det.track_id.map(load_team_map(folder / "track_teams.csv"))
    players = det[det.team.isin(["Team 1", "Team 2"])].copy()
    players["kind"] = "player"
    players["x"] = (players.x1 + players.x2) / (2 * height)
    players["y"] = players.y2 / height
    # Perspective proxy. Both axes use image height to preserve distances.
    players["reach"] = .75 * (players.y2 - players.y1) / height
    balls = pd.read_csv(folder / "ball.csv")
    # Optional per-recording exclusion for a visible technical area.
    bounds = folder / "ball_bounds.csv"
    if bounds.exists():
        bound = pd.read_csv(bounds).iloc[0]
        if not 0 <= bound.min_y < bound.max_y <= 1:
            raise ValueError("Invalid normalized ball bounds")
        balls = balls[(balls.cy / height).between(bound.min_y, bound.max_y)].copy()
    if game:
        radar = (balls.cx / width).between(825/1920, 1095/1920) & (
            balls.cy / height).between(870/1080, 1032/1080)
        balls = balls[~radar].copy()
    balls["kind"] = "ball"
    balls["x"], balls["y"] = balls.cx / height, balls.cy / height
    obs = pd.concat([players, balls], ignore_index=True)
    obs["space"] = "image_height"
    return obs


def export(video, folder, game=False, limit=None):
    folder = Path(folder)
    time, width, height = timeline(video, limit)
    obs = camera(folder, height, width, game)
    if not obs.frame.isin(time.frame).all():
        raise ValueError("Video and tracking frames do not match")
    time.to_csv(folder / "timeline.csv", index=False)
    obs.merge(time, on="frame")[COLUMNS].sort_values("frame").to_csv(
        folder / "observations.csv", index=False, float_format="%.7f")
    return len(time)


def pitch_point(x, y):
    """Approximate standard pitch from the inside edges of the radar."""
    return (x - 8) * 105 / 263, (y - 8) * 68 / 155


def export_radar(video, folder):
    from ef_radar import locate

    directory = folder / "pitch"
    directory.mkdir(exist_ok=True)
    time = pd.read_csv(folder / "timeline.csv")
    cap = cv2.VideoCapture(str(video))
    rows = []
    for frame in time.frame:
        if not cap.grab():
            raise ValueError("Radar and timeline lengths differ")
        if frame % 3:
            continue
        ok, image = cap.retrieve()
        if not ok:
            continue
        if image.shape[:2] != (1080, 1920):
            image = cv2.resize(image, (1920, 1080))
        found = locate(image[865:1040, 820:1100])
        if found is None:
            continue
        ball, red, white = found
        for team, points in [("red", red), ("white", white), (None, [ball])]:
            for point in points:
                x, y = pitch_point(*point)
                if 0 <= x <= 105 and 0 <= y <= 68:
                    rows.append((frame, "player" if team else "ball", team, x, y))
    cap.release()
    obs = pd.DataFrame(rows, columns=["frame", "kind", "team", "x", "y"])
    obs["track_id"] = obs["confidence"] = np.nan
    # The yellow marker obscures white players disproportionately. Keep
    # their positions for plotting, disable contact inference on this feed.
    obs["reach"] = np.nan
    obs["space"] = "pitch_m"
    obs.merge(time, on="frame")[COLUMNS].to_csv(directory / "observations.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--game", action="store_true")
    parser.add_argument("--radar-only", action="store_true")
    args = parser.parse_args()
    if args.radar_only:
        export_radar(args.video, args.folder)
        raise SystemExit(0)
    print(export(args.video, args.folder, args.game))
