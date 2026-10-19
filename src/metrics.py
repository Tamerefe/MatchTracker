"""Statistics engine.

Reads a detection CSV produced by :mod:`analyze_video` and derives per-track
and overall statistics with pandas.

Metric naming is deliberately literal. A "track" is a persistent tracking ID
assigned by the tracker -- it is NOT a verified football player identity, and
the time between a track's first and last observation is NOT continuous
on-pitch time (a track can be lost and a new ID assigned, or an ID can be
reused for a different person). Keep these caveats in any downstream display.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

# Columns the detection CSV is expected to contain.
DETECTION_COLUMNS = [
    "frame",
    "timestamp_seconds",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]

DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_STATS_CSV = os.path.join("outputs", "player_statistics.csv")

# Column order for the per-track statistics output.
STATS_COLUMNS = [
    "track_id",
    "detection_count",
    "first_timestamp_seconds",
    "last_timestamp_seconds",
    "first_to_last_interval_seconds",
    "mean_confidence",
]


def _empty_stats_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=STATS_COLUMNS)


def load_detections(csv_path: str) -> pd.DataFrame:
    """Load a detection CSV into a DataFrame.

    Missing file or empty file -> returns an empty frame with the expected
    columns rather than raising, so the dashboard and CLI degrade gracefully.
    """
    if not csv_path or not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return pd.DataFrame(columns=DETECTION_COLUMNS)

    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=DETECTION_COLUMNS)

    # Ensure all expected columns exist even if the CSV is partial.
    for col in DETECTION_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def compute_statistics(detections: pd.DataFrame) -> pd.DataFrame:
    """Compute per-track statistics from a detections DataFrame.

    Rows whose ``track_id`` is missing (the tracker produced a detection but
    assigned no ID) are excluded from per-track stats -- an untracked
    detection cannot be attributed to any track. Use
    :func:`compute_overall_summary` for counts that include them.

    Returns a DataFrame with columns :data:`STATS_COLUMNS`, one row per track,
    sorted by descending detection count.
    """
    if detections is None or detections.empty:
        return _empty_stats_frame()

    df = detections.copy()

    # Coerce numeric columns; unparseable values become NaN.
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["timestamp_seconds"] = pd.to_numeric(df["timestamp_seconds"], errors="coerce")

    # Exclude detections with no tracking ID from per-track statistics.
    tracked = df.dropna(subset=["track_id"])
    if tracked.empty:
        return _empty_stats_frame()

    grouped = tracked.groupby("track_id")
    stats = grouped.agg(
        detection_count=("track_id", "size"),
        first_timestamp_seconds=("timestamp_seconds", "min"),
        last_timestamp_seconds=("timestamp_seconds", "max"),
        mean_confidence=("confidence", "mean"),
    ).reset_index()

    stats["first_to_last_interval_seconds"] = (
        stats["last_timestamp_seconds"] - stats["first_timestamp_seconds"]
    )

    # Present track_id as an integer label where possible.
    stats["track_id"] = stats["track_id"].astype("int64")
    stats = stats[STATS_COLUMNS].sort_values(
        "detection_count", ascending=False
    ).reset_index(drop=True)
    return stats


def compute_overall_summary(detections: pd.DataFrame) -> dict:
    """Return overall counts across the whole detection set.

    ``total_detections`` counts every detection row, including untracked ones.
    ``unique_track_ids`` and ``mean_confidence`` consider tracked detections.
    """
    if detections is None or detections.empty:
        return {
            "total_detections": 0,
            "detections_without_track_id": 0,
            "unique_track_ids": 0,
            "mean_confidence": 0.0,
        }

    df = detections.copy()
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

    total = int(len(df))
    without_id = int(df["track_id"].isna().sum())
    unique_ids = int(df["track_id"].dropna().nunique())
    mean_conf = df["confidence"].mean()
    mean_conf = float(mean_conf) if pd.notna(mean_conf) else 0.0

    return {
        "total_detections": total,
        "detections_without_track_id": without_id,
        "unique_track_ids": unique_ids,
        "mean_confidence": mean_conf,
    }


def save_statistics(stats: pd.DataFrame, output_path: str) -> str:
    """Write the per-track statistics to ``output_path`` and return it."""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    stats.to_csv(output_path, index=False)
    return output_path


def generate_statistics(
    detections_csv: str = DEFAULT_DETECTIONS_CSV,
    output_csv: str = DEFAULT_STATS_CSV,
) -> tuple[pd.DataFrame, dict]:
    """End-to-end: load detections, compute stats, save, return (stats, summary)."""
    detections = load_detections(detections_csv)
    stats = compute_statistics(detections)
    summary = compute_overall_summary(detections)
    save_statistics(stats, output_csv)
    return stats, summary


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-track statistics from a detections CSV."
    )
    parser.add_argument(
        "--detections",
        default=DEFAULT_DETECTIONS_CSV,
        help=f"Input detections CSV (default: {DEFAULT_DETECTIONS_CSV}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_STATS_CSV,
        help=f"Output statistics CSV (default: {DEFAULT_STATS_CSV}).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if not os.path.exists(args.detections):
        print(
            f"[metrics] Detections file not found: {args.detections}\n"
            f"[metrics] Run the analyzer first, e.g.:\n"
            f"    python src/analyze_video.py --input videos/your_clip.mp4"
        )
        return 1

    stats, summary = generate_statistics(args.detections, args.output)

    print("=== Overall summary ===")
    print(f"  Total detections (all rows)   : {summary['total_detections']}")
    print(f"  Detections without a track ID : {summary['detections_without_track_id']}")
    print(f"  Unique tracking IDs           : {summary['unique_track_ids']}")
    print(f"  Mean detection confidence     : {summary['mean_confidence']:.4f}")
    print(f"\n=== Per-track statistics ({len(stats)} tracks) ===")
    if stats.empty:
        print("  (no tracked detections)")
    else:
        print(stats.to_string(index=False))
    print(f"\n[metrics] Saved statistics to: {args.output}")
    print(
        "[metrics] Note: a track ID is a tracker label, not a verified player "
        "identity; the first-to-last interval is not continuous on-pitch time."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
