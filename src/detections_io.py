"""Shared loading/cleaning for the detections CSV and the team mapping.

Several post-processing steps (teams, analytics, possession, jersey OCR) read
``detections.csv`` and ``track_teams.csv``. They all need the same defence: an
output CSV can be corrupted by an external process touching it mid-write
(NUL/blank cells were observed in practice), so required columns are coerced to
numbers and malformed rows are dropped instead of crashing on ``int(NaN)``.

``metrics.load_detections`` intentionally does NOT use this: it keeps rows with
a missing track ID so it can count untracked detections separately.
"""

from __future__ import annotations

import os

import pandas as pd

# Columns every per-detection consumer needs.
REQUIRED_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2"]


def clean_detections(df: pd.DataFrame, required=REQUIRED_COLUMNS) -> pd.DataFrame:
    """Return a cleaned copy: required columns numeric, malformed rows dropped.

    ``frame`` and ``track_id`` are cast to int64. Raises ValueError if a
    required column is missing entirely.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"detections CSV missing column(s): {', '.join(missing)}")
    out = df.copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=list(required))
    for col in ("frame", "track_id"):
        if col in required:
            out[col] = out[col].astype("int64")
    return out


def read_detections(path: str, required=REQUIRED_COLUMNS) -> pd.DataFrame:
    """Read and clean a detections CSV."""
    return clean_detections(pd.read_csv(path), required)


def load_team_map(teams_csv: str | None) -> dict[int, str]:
    """Return {track_id: team label} from track_teams.csv, or {} if unavailable."""
    if not teams_csv or not os.path.exists(teams_csv) or os.path.getsize(teams_csv) == 0:
        return {}
    teams = pd.read_csv(teams_csv)
    if "track_id" not in teams.columns or "team" not in teams.columns:
        return {}
    teams["track_id"] = pd.to_numeric(teams["track_id"], errors="coerce")
    teams = teams.dropna(subset=["track_id"])
    return {int(tid): team for tid, team in zip(teams["track_id"], teams["team"])}
