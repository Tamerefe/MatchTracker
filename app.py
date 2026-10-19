"""Streamlit dashboard for the Football AI Analyzer.

Run with:
    streamlit run app.py

The dashboard only *reads* the outputs produced by the analysis + post-
processing steps (outputs/*.mp4, outputs/*.csv). It performs no detection,
tracking, or classification itself. All paths are resolved relative to this
file, so the app works from any checkout location and for any user -- no
hardcoded usernames.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the local `src` package importable regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import metrics  # noqa: E402  (import after sys.path tweak)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ANNOTATED_VIDEO = OUTPUTS_DIR / "annotated.mp4"
TEAMS_VIDEO = OUTPUTS_DIR / "annotated_teams.mp4"
DETECTIONS_CSV = OUTPUTS_DIR / "detections.csv"
STATS_CSV = OUTPUTS_DIR / "player_statistics.csv"
TEAMS_CSV = OUTPUTS_DIR / "track_teams.csv"
JERSEY_CSV = OUTPUTS_DIR / "jersey_numbers.csv"

st.set_page_config(page_title="Football AI Analyzer", layout="wide")

st.title("Football AI Analyzer")
st.caption(
    "Person detection, multi-object tracking, and team colour clustering for a "
    "short football clip."
)


def _swatch(hex_color: str, size: int = 14) -> str:
    return (
        f"<span style='display:inline-block;width:{size}px;height:{size}px;"
        f"background:{hex_color};border:1px solid #888;vertical-align:middle;"
        f"margin-right:6px;border-radius:3px;'></span>"
    )


def _load_csv(path: Path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


# --- Honesty / scope banner -------------------------------------------------
st.warning(
    "These are automatic model outputs and have **not** been independently "
    "verified. A *track ID* is a tracker label, not a confirmed player identity; "
    "the first-to-last interval is **not** continuous time on the pitch; and "
    "**teams are colour clusters, not verified clubs**. No pass, shot, speed, or "
    "distance is measured. Jersey numbers are only read when the footage is "
    "zoomed enough (see the Jersey numbers panel).",
    icon="⚠️",
)

# --- Processing status ------------------------------------------------------
has_video = ANNOTATED_VIDEO.exists()
has_detections = DETECTIONS_CSV.exists() and DETECTIONS_CSV.stat().st_size > 0

if has_detections:
    st.success("Status: analysis outputs found.")
else:
    st.info(
        "Status: no analysis outputs yet. Generate them first:\n\n"
        "```\npython src/analyze_video.py --input videos/your_clip.mp4\n"
        "python src/classify_teams.py --video videos/your_clip.mp4\n```"
    )

# --- Load data (robust to missing/empty files) ------------------------------
detections = metrics.load_detections(str(DETECTIONS_CSV))
stats = metrics.compute_statistics(detections)
summary = metrics.compute_overall_summary(detections)
teams_df = _load_csv(TEAMS_CSV)
jersey_df = _load_csv(JERSEY_CSV)

# track_id -> team label / colour maps
team_by_track = {}
color_by_track = {}
if not teams_df.empty and "track_id" in teams_df.columns:
    team_by_track = dict(zip(teams_df["track_id"], teams_df["team"]))
    color_by_track = dict(zip(teams_df["track_id"], teams_df["color_hex"]))

# --- Top-line metrics -------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Unique tracked IDs", summary["unique_track_ids"])
col2.metric("Total detections", summary["total_detections"])
col3.metric("Mean detection confidence", f"{summary['mean_confidence']:.3f}")
n_teams = teams_df["team"].nunique() if not teams_df.empty else 0
col4.metric("Colour groups (teams)", n_teams if n_teams else "—")

if summary["detections_without_track_id"]:
    st.caption(
        f"{summary['detections_without_track_id']} detection(s) had no track ID "
        "and are excluded from per-track statistics."
    )

st.divider()

# --- Teams panel ------------------------------------------------------------
st.subheader("Teams (jersey-colour clusters)")
if teams_df.empty:
    st.info(
        "No team classification found. Generate it with:\n\n"
        "```\npython src/classify_teams.py --video videos/your_clip.mp4\n```"
    )
else:
    st.caption(
        "Tracks grouped by shirt colour. **Team 1 / Team 2** are the two largest "
        "colour groups; **Other** is usually goalkeepers, referees and sideline "
        "staff. These are colour clusters, not verified clubs."
    )
    grp = (
        teams_df.groupby("team")
        .agg(tracks=("track_id", "nunique"), color_hex=("color_hex", "first"))
        .reset_index()
        .sort_values("tracks", ascending=False)
    )
    cols = st.columns(max(len(grp), 1))
    for col, (_, row) in zip(cols, grp.iterrows()):
        col.markdown(
            f"{_swatch(row['color_hex'], 18)} **{row['team']}**<br>"
            f"{int(row['tracks'])} tracks<br>"
            f"<code>{row['color_hex']}</code>",
            unsafe_allow_html=True,
        )

st.divider()

# --- Annotated video (with team-colour toggle) ------------------------------
st.subheader("Annotated video")
video_choice = None
options = []
if TEAMS_VIDEO.exists():
    options.append("Team colours")
if has_video:
    options.append("Tracking IDs")

if options:
    video_choice = st.radio("View", options, horizontal=True, label_visibility="collapsed")
    chosen = TEAMS_VIDEO if video_choice == "Team colours" else ANNOTATED_VIDEO
    try:
        with open(chosen, "rb") as fh:
            st.video(fh.read())
    except Exception as exc:  # pragma: no cover - UI guard
        st.error(f"Could not display the video: {exc}")
    st.caption(
        "If the video does not play inline, your browser may not support this "
        "MP4 codec. See the README 'Codec / browser playback' section for an "
        "optional FFmpeg re-encode to H.264."
    )
else:
    st.info("No annotated video found yet in `outputs/`.")

st.divider()

# --- Statistics table (with team column merged in) --------------------------
st.subheader("Per-track statistics")
st.caption(
    "Sortable. `first_to_last_interval_seconds` is the span between a track's "
    "first and last observation, not playing time."
)
if stats.empty:
    st.info("No tracked detections to summarize.")
else:
    stats_display = stats.copy()
    if team_by_track:
        stats_display.insert(1, "team", stats_display["track_id"].map(team_by_track))
        stats_display.insert(2, "jersey_color", stats_display["track_id"].map(color_by_track))
    st.dataframe(stats_display, use_container_width=True, hide_index=True)
    st.download_button(
        "Download player_statistics.csv",
        data=stats_display.to_csv(index=False).encode("utf-8"),
        file_name="player_statistics.csv",
        mime="text/csv",
    )

st.divider()

# --- Jersey numbers panel ---------------------------------------------------
st.subheader("Jersey numbers (experimental)")
if not JERSEY_CSV.exists():
    st.info(
        "Not run yet. Try:\n\n"
        "```\npython src/recognize_jerseys.py --video videos/your_clip.mp4\n```"
    )
elif jersey_df.empty:
    st.warning(
        "Jersey-number recognition ran but read **no** numbers. On wide broadcast "
        "footage the numbers are only a few pixels tall and are not reliably "
        "readable. Use zoomed/close footage and install an OCR backend "
        "(`pip install easyocr`) to attempt it. This is expected, not a failure."
    )
else:
    st.caption(
        "Best-effort readings on sufficiently-zoomed detections. A number is not "
        "a verified identity."
    )
    st.dataframe(jersey_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download jersey_numbers.csv",
        data=jersey_df.to_csv(index=False).encode("utf-8"),
        file_name="jersey_numbers.csv",
        mime="text/csv",
    )

st.divider()

# --- Detection records ------------------------------------------------------
st.subheader("Detection records")
if detections.empty:
    st.info("No detection records found.")
else:
    st.caption(f"{len(detections)} rows. Showing up to the first 1000 below.")
    st.dataframe(detections.head(1000), use_container_width=True, hide_index=True)
    st.download_button(
        "Download detections.csv",
        data=detections.to_csv(index=False).encode("utf-8"),
        file_name="detections.csv",
        mime="text/csv",
    )

# --- Persist a stats CSV for parity with the CLI ----------------------------
if not stats.empty:
    try:
        metrics.save_statistics(stats, str(STATS_CSV))
    except Exception:  # pragma: no cover - best-effort only
        pass
