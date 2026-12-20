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

OUTPUTS_ROOT = PROJECT_ROOT / "outputs"


def _discover_runs(root: Path) -> list[Path]:
    """Include standalone eFootball panel scans and tracking runs."""
    names = ("detections.csv", "efootball_stats.csv")
    runs = sorted({path.parent for name in names for path in root.rglob(name)})
    return runs or [root]


st.set_page_config(page_title="Football AI Analyzer", layout="wide")

# --- Run selection ----------------------------------------------------------
_runs = _discover_runs(OUTPUTS_ROOT)
_labels = [
    "outputs/ (default)" if r == OUTPUTS_ROOT
    else r.relative_to(PROJECT_ROOT).as_posix()
    for r in _runs
]
_choice = st.sidebar.selectbox(
    "Analysis run", _labels, index=_labels.index(st.query_params.get("run"))
    if st.query_params.get("run") in _labels else 0,
    help="Folders under outputs/ that contain detections.csv or efootball_stats.csv. Runs saved with "
         "--outputs-dir appear here.",
)
OUTPUTS_DIR = _runs[_labels.index(_choice)]

ANNOTATED_VIDEO = OUTPUTS_DIR / "annotated_web.mp4"
if not ANNOTATED_VIDEO.exists():
    ANNOTATED_VIDEO = OUTPUTS_DIR / "annotated.mp4"
TEAMS_VIDEO = OUTPUTS_DIR / "annotated_teams.mp4"
DETECTIONS_CSV = OUTPUTS_DIR / "detections.csv"
STATS_CSV = OUTPUTS_DIR / "player_statistics.csv"
TEAMS_CSV = OUTPUTS_DIR / "track_teams.csv"
JERSEY_CSV = OUTPUTS_DIR / "jersey_numbers.csv"
ANALYTICS_CSV = OUTPUTS_DIR / "team_analytics.csv"
POSSESSION_CSV = OUTPUTS_DIR / "possession_no_radar.csv"
if not POSSESSION_CSV.exists():
    POSSESSION_CSV = OUTPUTS_DIR / "possession.csv"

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


shared = _load_csv(OUTPUTS_DIR / "analysis_summary.csv")
if not shared.empty:
    st.subheader("Ortak futbol analizi · Kamera")
    row = shared.iloc[0]
    timeline = _load_csv(OUTPUTS_DIR / "timeline.csv")
    total = len(timeline)
    cols = st.columns(4)
    cols[0].metric("Top görülen kare", f"{row.ball_frames} / {total}")
    cols[1].metric("Takım atanabilen kare", int(row.assigned))
    cols[2].metric("Pas adayı", int(row.pass_candidates))
    cols[3].metric("Top değişimi adayı", int(row.turnover_candidates))
    st.caption("Oyuncu ayağına yakınlık ve takip numarası kullanılır. "
               "Kesin pas veya topa sahip olma istatistiği değildir.")
    if row.assigned:
        st.write("Atanan karelerin dağılımı · " + " · ".join(
            f"{team} %{100 * row[team] / row.assigned:.1f}"
            for team in shared.columns if team.startswith("Team ")))
    events = _load_csv(OUTPUTS_DIR / "events.csv")
    if not events.empty:
        with st.expander("Olay adaylarını incele"):
            st.dataframe(events, hide_index=True)
            st.download_button("Olayları indir", events.to_csv(index=False), "events.csv")
    pitch = _load_csv(OUTPUTS_DIR / "pitch" / "analysis_summary.csv")
    if not pitch.empty:
        st.caption(f"Radar · 105 × 68 m varsayımıyla {pitch.iloc[0].ball_frames} top konumu. "
                   "Radar işaretlerinin kalıcı oyuncu kimliği yok.")
    with st.expander("Kayıtları karşılaştır"):
        records = []
        for label, folder in zip(_labels, _runs):
            report = _load_csv(folder / "analysis_summary.csv")
            if report.empty:
                continue
            frames = len(_load_csv(folder / "timeline.csv"))
            if frames:
                metrics_row = report.iloc[0]
                records.append({"Kayıt": label, "Kare": frames,
                                "Top adayı (%)": round(100 * metrics_row.ball_frames / frames, 2),
                                "Takım atanan (%)": round(100 * metrics_row.assigned / frames, 2),
                                "Pas adayı": int(metrics_row.pass_candidates),
                                "El değiştirme adayı": int(metrics_row.turnover_candidates)})
        st.caption("Yüzdeler tüm video kareleri içindeki payı gösterir. Doğruluk ölçümü değildir.")
        st.dataframe(pd.DataFrame(records), hide_index=True)
    st.divider()

game_stats = _load_csv(OUTPUTS_DIR / "efootball_stats.csv")
if not game_stats.empty:
    st.subheader("eFootball · Devre arası")
    st.caption("Bu veriler videodaki oyun tablosundan okundu. Saha takibi ayrı bir tahmindir.")
    st.dataframe(game_stats, hide_index=True, height=530)
    history = _load_csv(OUTPUTS_DIR / "score_history.csv")
    if not history.empty:
        st.caption("Skorun ilk doğrulandığı video saniyesi gol anından farklı olabilir.")
        st.dataframe(history.rename(columns={"video_seconds": "Video (sn)", "frame": "Kare",
                                             "home": "Ev sahibi", "away": "Deplasman"}), hide_index=True)
    radar = _load_csv(OUTPUTS_DIR / "radar.csv")
    if "contact" in radar:
        with st.expander("Deneysel radar ölçümü"):
            counts = radar["contact"].value_counts()
            st.write(f"Kırmızı {counts.get('red', 0)} · Beyaz {counts.get('white', 0)} · "
                     f"Belirsiz {counts.get('unknown', 0)} örnek")
            st.caption("Her üç kareden birinde sarı halkanın çevresindeki renkler sayılır. "
                       "Bu sayılar topa sahip olma süresini ölçmez.")
    if not DETECTIONS_CSV.exists() or not (OUTPUTS_DIR / "player_statistics.csv").exists():
        st.stop()
    st.subheader("Saha takibi")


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
    st.success(f"Status: analysis outputs found — showing run `{_choice}`.")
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

# --- Team analytics panel ---------------------------------------------------
st.subheader("Team analytics")
analytics_df = _load_csv(ANALYTICS_CSV)
if analytics_df.empty:
    st.info(
        "No analytics yet. Generate with:\n\n"
        "```\npython src/analytics.py\n```"
    )
else:
    st.caption(
        "Players detected per team over time (image-space; camera motion is not "
        "corrected, so read as on-screen counts)."
    )
    try:
        pivot = analytics_df.pivot_table(
            index="frame", columns="team", values="n_players", fill_value=0
        )
        st.line_chart(pivot)
    except Exception as exc:  # pragma: no cover - UI guard
        st.warning(f"Could not chart analytics: {exc}")

st.divider()

# --- Possession panel -------------------------------------------------------
if shared.empty:
    st.subheader("Legacy possession (experimental, proximity-based)")
    if POSSESSION_CSV.name == "possession_no_radar.csv":
        st.caption("Mini haritanın kapladığı bölgedeki top adayları bu tahminden çıkarıldı. "
                   "İşaretli videoda ve ball.csv içinde ham tespitler görünür.")
    possession_df = _load_csv(POSSESSION_CSV)
    if possession_df.empty:
        st.info(
            "No possession data. Run analysis with ball detection:\n\n"
            "```\npython src/run_pipeline.py --input videos/your_clip.mp4 --detect-ball --ball-conf 0.12\n```"
        )
    else:
        counts = possession_df["team"].value_counts()
        total = int(counts.sum())
        st.caption(
            f"Based on **{total}** frames where the ball was detected (nearest-player "
            "heuristic). On wide footage the ball is detected in only a fraction of "
            "frames, so treat this as indicative, not true possession."
        )
        pcols = st.columns(max(len(counts), 1))
        for col, (team, c) in zip(pcols, counts.items()):
            col.metric(team, f"{100*c/total:.0f}%", f"{int(c)} frames")

    st.divider()

# --- Heatmaps panel ---------------------------------------------------------
st.subheader("Position heatmaps")
heatmap_imgs = sorted(OUTPUTS_DIR.glob("heatmap_*.png"))
if not heatmap_imgs:
    st.info(
        "No heatmaps yet. Generate with:\n\n"
        "```\npython src/make_heatmaps.py --video videos/your_clip.mp4\n```"
    )
else:
    st.caption(
        "On-screen foot-position density per team. Image-space: camera pans are "
        "not corrected, so this shows where each team appeared on screen."
    )
    hcols = st.columns(min(len(heatmap_imgs), 3))
    for col, img in zip(hcols, heatmap_imgs):
        col.image(str(img), caption=img.stem.replace("heatmap_", "").replace("_", " "), use_container_width=True)

st.divider()

# --- Jersey numbers panel ---------------------------------------------------
st.subheader("Jersey numbers (experimental)")
if not JERSEY_CSV.exists():
    st.info(
        "Not run yet. Try:\n\n"
        "```\npython src/recognize_jerseys.py --video videos/your_clip.mp4 --ocr\n```\n"
        "(`--ocr` needs `pip install easyocr`; without it you get the legibility report only.)"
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
