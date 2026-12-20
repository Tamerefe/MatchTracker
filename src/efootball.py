"""Read the standard 16:9 eFootball HUD and Turkish halftime panel."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Normalized digit samples 0..9 from the in-game clock, independent of stats.
DIGITS = np.array(np.hsplit(cv2.imread(str(Path(__file__).with_name("ef_digits.png")), 0), 10)) > 127
FIELDS = ["Gol", "Topa sahip olma (%)", "Şut", "Kaleyi bulan şut", "Faul",
          "Ofsayt", "Köşe vuruşu", "Serbest vuruş", "Pas", "Başarılı pas",
          "Orta", "Top kesme", "Top çalma", "Kurtarış"]


def number(mask, height, percent=False):
    boxes = sorted([list(b[:4]) for b in cv2.connectedComponentsWithStats(
        mask.astype(np.uint8))[2][1:] if abs(b[3] - height) <= 2])
    if percent:
        # The slash of the leading % is also full height.
        boxes = boxes[1:]
    if not 1 <= len(boxes) <= 3:
        return None
    value = 0
    for x, y, w, h in boxes:
        glyph = cv2.resize(mask[y:y+h, x:x+w].astype(np.float32), (18, 25)) > .5
        errors = (DIGITS != glyph).mean(axis=(1, 2))
        if errors.min() > .22:
            return None
        value = value * 10 + int(errors.argmin())
    return value


def panel(g):
    if any((g[y, 610:1310] > 140).mean() < .9 for y in (330, 456, 582, 708)):
        return None
    result = [tuple(number(g[180:235, x-30:x+30] < 100, 34) for x in (882, 1038))]
    for i in range(13):
        y = 309 + 42*i
        result.append(tuple(number(g[y-15:y+15, x-43:x+43] > 115, 19, i == 0)
                            for x in (720, 1200)))
    if any(None in pair for pair in result) or sum(result[1]) != 100:
        return None
    for goals, _, shots, on_target, *rest in zip(*result):
        if on_target > shots or rest[5] > rest[4]:
            return None
    return tuple(result)


def score(g):
    cells = [g[74:118, x:x+44] for x in (224, 273)]
    if any((cell > 150).mean() < .7 for cell in cells):
        return None
    pair = tuple(number(cell < 100, 25) for cell in cells)
    return pair if None not in pair else None


def scan(video, output):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(video)
    output.mkdir(exist_ok=True, parents=True)
    panels = Counter()
    timeline = []
    pending = None
    repeats = 0
    index = -1
    while cap.grab():
        index += 1
        if index % 10:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if frame.shape[:2] != (1080, 1920):
            frame = cv2.resize(frame, (1920, 1080))
        g = frame[:, :, 1]
        stats = panel(g)
        if stats:
            panels[stats] += 1
        pair = score(g)
        if pair != pending:
            pending = pair
            repeats = 0
            start = (index, round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, 2))
        repeats += 1
        if pair and repeats == 3 and (not timeline or timeline[-1][2:] != pair):
            timeline.append(start + pair)
    cap.release()
    with (output / "score_history.csv").open("w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows([("frame", "video_seconds", "home", "away"), *timeline])
    print(index+1, timeline, panels.most_common(2))
    if not panels or panels.most_common(1)[0][1] < 3:
        raise ValueError("No stable halftime panel found")
    values = panels.most_common(1)[0][0]
    with (output / "efootball_stats.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["İstatistik", "Ev sahibi", "Deplasman"])
        for label, pair in zip(FIELDS, values):
            writer.writerow([label, *pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scan(args.video, args.output)
