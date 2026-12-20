"""One-command pipeline: detect+track -> statistics -> team classification
(-> optional jersey numbers), writing all outputs to one directory.

Usage:
    python src/run_pipeline.py --input videos/match1.mp4
    python src/run_pipeline.py --input videos/clip.mp4 --model yolo11s.pt \
        --imgsz 1280 --conf 0.4 --tracker botsort --roi-mode green

This simply orchestrates the existing modules (analyze_video, metrics,
classify_teams, recognize_jerseys) so you don't run them one by one. It runs
detection once; the statistics and team steps reuse the detections CSV.

Honest scope is unchanged: track IDs are not verified player identities, teams
are colour clusters not clubs, and jersey numbers are only attempted (opt-in)
when the footage is zoomed enough.
"""

from __future__ import annotations

import argparse
import os
import time

import analyze_video
import metrics
import classify_teams
import recognize_jerseys
import analytics
import make_heatmaps
import possession
import observations
import football_engine


def build_output_paths(outputs_dir: str) -> dict:
    """Return the standard output file paths under ``outputs_dir``."""
    return {
        "annotated_video": os.path.join(outputs_dir, "annotated.mp4"),
        "detections_csv": os.path.join(outputs_dir, "detections.csv"),
        "stats_csv": os.path.join(outputs_dir, "player_statistics.csv"),
        "teams_csv": os.path.join(outputs_dir, "track_teams.csv"),
        "teams_video": os.path.join(outputs_dir, "annotated_teams.mp4"),
        "jersey_csv": os.path.join(outputs_dir, "jersey_numbers.csv"),
        "analytics_csv": os.path.join(outputs_dir, "team_analytics.csv"),
        "ball_csv": os.path.join(outputs_dir, "ball.csv"),
        "possession_csv": os.path.join(outputs_dir, "possession.csv"),
    }


def run_pipeline(
    input_path: str,
    outputs_dir: str = "outputs",
    model: str = analyze_video.DEFAULT_MODEL,
    tracker: str = "bytetrack",
    conf: float = analyze_video.DEFAULT_CONF,
    imgsz: int = 640,
    device=None,
    roi_mode: str = "none",
    min_box_height: int = 0,
    max_frames=None,
    do_teams: bool = True,
    do_team_video: bool = True,
    teams_k: int = 3,
    do_jersey: bool = False,
    recognize: bool = False,
    detect_ball: bool = False,
    ball_conf: float | None = None,
    do_analytics: bool = True,
    do_heatmaps: bool = False,
    pitch_corners=None,
    source="broadcast",
    ball_model=None,
    ball_motion=True,
    compensate_camera=False,
) -> dict:
    """Run the full pipeline and return a consolidated result dict."""
    os.makedirs(outputs_dir, exist_ok=True)
    paths = build_output_paths(outputs_dir)
    result = {"steps": {}, "paths": paths}
    t0 = time.time()

    # 1) Detection + tracking -------------------------------------------------
    print("\n========== [1] Detection + tracking ==========")
    analyze_summary = analyze_video.analyze_video(
        input_path=input_path,
        model_path=model,
        tracker=tracker,
        output_video=paths["annotated_video"],
        detections_csv=paths["detections_csv"],
        conf=conf,
        imgsz=imgsz,
        device=device,
        max_frames=max_frames,
        min_box_height=min_box_height,
        roi_mode=roi_mode,
        detect_ball=detect_ball,
        ball_csv=paths["ball_csv"],
        ball_conf=ball_conf,
        ball_model=ball_model,
        ball_motion=ball_motion,
        compensate_camera=compensate_camera,
    )
    result["steps"]["analyze"] = analyze_summary
    frame_width = None  # filled from metadata for the side-read
    try:
        frame_width = int(analyze_summary.get("width")) if analyze_summary.get("width") else None
    except Exception:
        frame_width = None

    # 2) Statistics -----------------------------------------------------------
    print("\n========== [2] Statistics ==========")
    stats, stats_summary = metrics.generate_statistics(
        paths["detections_csv"], paths["stats_csv"]
    )
    result["steps"]["metrics"] = stats_summary
    print(f"[pipeline] Unique tracking IDs : {stats_summary['unique_track_ids']}")
    print(f"[pipeline] Total detections    : {stats_summary['total_detections']}")
    print(f"[pipeline] Mean confidence     : {stats_summary['mean_confidence']:.3f}")

    # 3) Team classification --------------------------------------------------
    if do_teams:
        print("\n========== [3] Team classification ==========")
        try:
            track_team, team_info, _colors, detections = classify_teams.classify(
                input_path, paths["detections_csv"], paths["teams_csv"], k=teams_k
            )
            result["steps"]["teams"] = {
                lbl: info["count"] for lbl, info in team_info.items()
            }
            for lbl in sorted(team_info):
                info = team_info[lbl]
                print(f"[pipeline]   {lbl:8s}: {info['count']:4d} tracks "
                      f"({classify_teams.teams_mod.bgr_to_hex(info['color'])})")
            if do_team_video:
                classify_teams.draw_team_video(
                    input_path, detections, track_team, team_info, paths["teams_video"]
                )
                print(f"[pipeline] Team video      : {paths['teams_video']}")
        except Exception as exc:
            print(f"[pipeline] Team classification skipped: {exc}")
            result["steps"]["teams"] = {"error": str(exc)}
    else:
        print("\n========== [3] Team classification (skipped) ==========")

    # 4) Team-aware analytics -------------------------------------------------
    if do_analytics:
        print("\n========== [4] Team analytics ==========")
        try:
            _pf, an_summary = analytics.generate_analytics(
                paths["detections_csv"], paths["teams_csv"], paths["analytics_csv"], frame_width
            )
            result["steps"]["analytics"] = an_summary
            for team in sorted(an_summary):
                info = an_summary[team]
                side = f" | {info['side']}" if "side" in info else ""
                print(f"[pipeline]   {team:10s}: avg {info['avg_players']:.1f} players/frame{side}")
        except Exception as exc:
            print(f"[pipeline] Analytics skipped: {exc}")
            result["steps"]["analytics"] = {"error": str(exc)}

    # 5) Heatmaps (optional) --------------------------------------------------
    if do_heatmaps:
        print("\n========== [5] Heatmaps ==========")
        try:
            written = make_heatmaps.generate(
                input_path, paths["detections_csv"], paths["teams_csv"], outputs_dir, pitch_corners
            )
            result["steps"]["heatmaps"] = len(written)
            print(f"[pipeline] Wrote {len(written)} heatmap image(s)")
        except Exception as exc:
            print(f"[pipeline] Heatmaps skipped: {exc}")
            result["steps"]["heatmaps"] = {"error": str(exc)}

    # 6) Possession (only if the ball was detected) ---------------------------
    if detect_ball:
        print("\n========== [6] Possession ==========")
        try:
            _pf, pos_summary = possession.generate_possession(
                paths["ball_csv"], paths["detections_csv"], paths["teams_csv"], paths["possession_csv"]
            )
            result["steps"]["possession"] = pos_summary
            print(f"[pipeline] Ball detected in {pos_summary['frames_with_ball']} frame(s); "
                  f"attributed {pos_summary['attributed']}")
            for team in sorted(k for k in pos_summary if k not in ("frames_with_ball", "attributed")):
                print(f"[pipeline]   {team:10s}: {pos_summary[team]}% (proximity, ball-frames only)")
        except Exception as exc:
            print(f"[pipeline] Possession skipped: {exc}")
            result["steps"]["possession"] = {"error": str(exc)}

    # 7) Jersey numbers (opt-in) ---------------------------------------------
    if do_jersey or recognize:
        print("\n========== [7] Jersey numbers ==========")
        try:
            # Only initialize EasyOCR when recognition is explicitly requested.
            reader = recognize_jerseys._build_easyocr_reader() if recognize else None
            if recognize and reader is None:
                print("[pipeline] --recognize-jerseys requested but EasyOCR is not installed "
                      "(pip install easyocr); doing legibility only.")
            report, track_numbers = recognize_jerseys.analyze(
                input_path, paths["detections_csv"], paths["jersey_csv"], reader=reader
            )
            result["steps"]["jersey"] = {
                "legible_pct": report["legible_pct"],
                "numbers_read": len(track_numbers),
                "ocr_backend": reader is not None,
            }
            print(f"[pipeline] Legible detections : {report['legible_pct']}% "
                  f"(region median {report['region_px_median']}px, need "
                  f">={report['min_required_px']}px)")
            if reader is not None:
                print(f"[pipeline] OCR attempted/accepted/rejected : "
                      f"{report['attempted_reads']}/{report['accepted_reads']}/{report['rejected_reads']}")
            print(f"[pipeline] Numbers read       : {len(track_numbers)}")
        except Exception as exc:
            print(f"[pipeline] Jersey recognition skipped: {exc}")
            result["steps"]["jersey"] = {"error": str(exc)}
    else:
        print("\n========== [7] Jersey numbers (skipped; use --jersey or --recognize-jerseys) ==========")

    if detect_ball and do_teams and "error" not in result["steps"]["teams"]:
        print("\n========== [8] Observations + football engine ==========")
        observations.export(input_path, outputs_dir, source == "efootball",
                            analyze_summary["frames_processed"])
        result["steps"]["football"] = football_engine.run(outputs_dir)

    result["elapsed_seconds"] = round(time.time() - t0, 2)

    print("\n========== Pipeline complete ==========")
    print(f"[pipeline] Total time : {result['elapsed_seconds']}s")
    print(f"[pipeline] Outputs in : {os.path.abspath(outputs_dir)}")
    for key, p in paths.items():
        if os.path.exists(p):
            print(f"             - {os.path.basename(p)}")
    print("[pipeline] Reminder: track IDs are not verified players; teams are "
          "colour clusters, not clubs.")
    return result


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the full football analysis pipeline in one command.")
    p.add_argument("--input", required=True, help="Input video path.")
    p.add_argument("--outputs-dir", default="outputs", help="Directory for all outputs.")
    p.add_argument("--model", default=analyze_video.DEFAULT_MODEL)
    p.add_argument("--tracker", default="bytetrack", help="'bytetrack' | 'botsort' | 'stock' | path.")
    p.add_argument("--conf", type=float, default=analyze_video.DEFAULT_CONF)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="'cpu', CUDA index like '0', or auto.")
    p.add_argument("--roi-mode", choices=("none", "green"), default="none")
    p.add_argument("--min-box-height", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--teams-k", type=int, default=3)
    p.add_argument("--no-teams", action="store_true", help="Skip team classification.")
    p.add_argument("--no-team-video", action="store_true", help="Skip the team-coloured video.")
    p.add_argument("--no-analytics", action="store_true", help="Skip team-aware analytics.")
    p.add_argument("--heatmaps", action="store_true", help="Also render per-team heatmaps.")
    p.add_argument("--jersey", action="store_true", help="Run the jersey legibility report (no OCR).")
    p.add_argument("--recognize-jerseys", action="store_true",
                   help="Attempt jersey-number OCR (needs: pip install easyocr).")
    p.add_argument("--source", choices=("broadcast", "efootball"), default="broadcast",
                   help="Observation adapter for the shared engine when using --detect-ball.")
    p.add_argument("--detect-ball", action="store_true", help="Detect the ball and estimate possession.")
    p.add_argument("--compensate-camera", action="store_true", help="Experimental pan and zoom correction.")
    p.add_argument("--no-ball-motion", action="store_true", help="Use legacy frame-wise selection.")
    p.add_argument("--ball-model", help="Separate detector weights for --detect-ball.")
    p.add_argument("--ball-conf", type=float, default=None, help="Separate (lower) ball confidence, e.g. 0.12.")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    try:
        run_pipeline(
            input_path=a.input,
            outputs_dir=a.outputs_dir,
            model=a.model,
            tracker=a.tracker,
            conf=a.conf,
            imgsz=a.imgsz,
            device=a.device,
            roi_mode=a.roi_mode,
            min_box_height=a.min_box_height,
            max_frames=a.max_frames,
            do_teams=not a.no_teams,
            do_team_video=not a.no_team_video,
            teams_k=a.teams_k,
            do_jersey=a.jersey,
            recognize=a.recognize_jerseys,
            detect_ball=a.detect_ball,
            source=a.source,
            ball_conf=a.ball_conf,
            ball_model=a.ball_model,
            ball_motion=not a.no_ball_motion,
            compensate_camera=a.compensate_camera,
            do_analytics=not a.no_analytics,
            do_heatmaps=a.heatmaps,
        )
    except analyze_video.VideoValidationError as exc:
        print(f"[pipeline] Invalid input: {exc}")
        return 2
    except Exception as exc:
        print(f"[pipeline] Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
