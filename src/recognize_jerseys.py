"""Attempt jersey-number recognition over a video + its detections CSV.

Honest behaviour:
- Always runs a LEGIBILITY analysis: how tall are the number regions, and what
  fraction of detections are even large enough to attempt OCR.
- If an OCR backend is available (EasyOCR, installed separately), it reads the
  legible crops and aggregates a number per track into outputs/jersey_numbers.csv.
- If no backend is installed, it reports the legibility stats and explains how to
  enable OCR -- it does NOT emit fake numbers.

EasyOCR is intentionally optional (a heavy dependency that, on wide broadcast
footage where numbers are a few pixels tall, cannot help). Install it only if
you have zoomed/close footage:  pip install easyocr
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

import jersey as jersey_mod

DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_OUT_CSV = os.path.join("outputs", "jersey_numbers.csv")


def _build_easyocr_reader(use_gpu=True):
    """Return an OCR callable backed by EasyOCR, or None if not installed."""
    try:
        import easyocr
    except Exception:
        return None
    reader = easyocr.Reader(["en"], gpu=use_gpu)

    def _call(crop_bgr):
        # allowlist digits; returns list of (text, conf)
        res = reader.readtext(crop_bgr, allowlist="0123456789")
        return [(txt, conf) for (_box, txt, conf) in res]

    return _call


def analyze(video_path, detections_csv, out_csv, reader=None, upscale=4):
    detections = pd.read_csv(detections_csv)
    detections = detections.dropna(subset=["track_id"])
    if detections.empty:
        raise ValueError("No tracked detections to analyze.")

    detections["h"] = detections["y2"] - detections["y1"]
    total = len(detections)
    legible_mask = detections["h"].apply(lambda h: jersey_mod.assess_legibility(h)[0])
    n_legible = int(legible_mask.sum())
    region_px = (0.30 * detections["h"]).astype(int)

    report = {
        "detections": total,
        "legible_detections": n_legible,
        "legible_pct": round(100 * n_legible / total, 1) if total else 0.0,
        "region_px_median": int(region_px.median()),
        "region_px_max": int(region_px.max()),
        "min_required_px": jersey_mod.MIN_NUMBER_REGION_PX,
    }

    track_numbers = {}
    if reader is not None and n_legible > 0:
        by_frame = defaultdict(list)
        for row in detections[legible_mask].itertuples(index=False):
            by_frame[int(row.frame)].append(
                (int(row.track_id), int(row.x1), int(row.y1), int(row.x2), int(row.y2))
            )
        per_track = defaultdict(list)
        cap = cv2.VideoCapture(video_path)
        try:
            for fidx in sorted(by_frame):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, frame = cap.read()
                if not ok:
                    continue
                H, W = frame.shape[:2]
                for tid, x1, y1, x2, y2 in by_frame[fidx]:
                    nx1, ny1, nx2, ny2 = jersey_mod.number_region(x1, y1, x2, y2)
                    nx1 = max(0, min(nx1, W - 1)); nx2 = max(0, min(nx2, W))
                    ny1 = max(0, min(ny1, H - 1)); ny2 = max(0, min(ny2, H))
                    if nx2 <= nx1 or ny2 <= ny1:
                        continue
                    crop = frame[ny1:ny2, nx1:nx2]
                    if upscale > 1:
                        crop = cv2.resize(crop, (crop.shape[1] * upscale, crop.shape[0] * upscale),
                                          interpolation=cv2.INTER_CUBIC)
                    res = jersey_mod.read_number(crop, reader)
                    if res is not None:
                        per_track[tid].append(res)
        finally:
            cap.release()

        for tid, readings in per_track.items():
            agg = jersey_mod.aggregate_readings(readings)
            if agg is not None:
                track_numbers[tid] = agg  # (number, support, mean_conf)

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "jersey_number", "support_frames", "mean_confidence"])
        for tid in sorted(track_numbers):
            num, sup, conf = track_numbers[tid]
            w.writerow([tid, num, sup, round(conf, 3)])

    return report, track_numbers


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Attempt jersey-number recognition (legibility-gated).")
    p.add_argument("--video", required=True)
    p.add_argument("--detections", default=DEFAULT_DETECTIONS_CSV)
    p.add_argument("--out-csv", default=DEFAULT_OUT_CSV)
    p.add_argument("--no-gpu", action="store_true", help="Use CPU for OCR if EasyOCR is installed.")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if not os.path.exists(a.detections):
        print(f"[jersey] Detections file not found: {a.detections}. Run analyze_video.py first.")
        return 1

    reader = _build_easyocr_reader(use_gpu=not a.no_gpu)
    report, track_numbers = analyze(a.video, a.detections, a.out_csv, reader=reader)

    print("=== Jersey-number legibility ===")
    print(f"  Detections                 : {report['detections']}")
    print(f"  Number-region height (px)  : median {report['region_px_median']}, max {report['region_px_max']}")
    print(f"  Needed for OCR (px)        : >= {report['min_required_px']}")
    print(f"  Legible detections         : {report['legible_detections']} ({report['legible_pct']}%)")

    if reader is None:
        print("\n[jersey] No OCR backend installed, so no numbers were read.")
        print("[jersey] To enable OCR on ZOOMED footage:  pip install easyocr")
    if report["legible_pct"] < 5:
        print("\n[jersey] VERDICT: this footage is too wide for jersey-number OCR "
              "(numbers are only a few pixels tall). Use zoomed/close footage, or a "
              "dedicated sports-jersey-number model, to read numbers reliably.")
    print(f"\n[jersey] Recognized numbers for {len(track_numbers)} tracks -> {a.out_csv}")
    print("[jersey] Note: a recognized number is a best-effort reading, not a verified identity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
