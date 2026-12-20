"""Detection + tracking engine.

Pipeline
--------
1. Validate the input video and read its metadata (``video_utils``).
2. Run Ultralytics YOLO person detection frame by frame.
3. Track detections across frames with ByteTrack (persistent track IDs).
4. Draw bounding boxes + track IDs and write an annotated MP4.
5. Stream detection records to a CSV.

Important honesty note
----------------------
A track ID is a label the tracker assigns to a box it believes belongs to the
same moving object across frames. It is NOT a verified football player
identity: IDs can switch when a player is occluded, and a single real player
may receive several IDs over a clip. Do not present a track ID as a player.

The engine processes frames one at a time via Ultralytics' streaming mode, so
the full video is never loaded into RAM.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from contextlib import ExitStack

import cv2

import pitch
import shots
from ball_motion import BallMotion
from camera_motion import CameraMotion
from video_utils import read_video_metadata, VideoValidationError

# Default locations (relative to the current working directory, which the
# README instructs you to set to the project root).
DEFAULT_MODEL = "yolo11n.pt"

# Ship a football-tuned ByteTrack config next to this file and use it by
# default (resolved absolutely so it works from any working directory). Pass
# --tracker bytetrack.yaml to fall back to Ultralytics' stock settings.
_HERE = os.path.dirname(os.path.abspath(__file__))
_FOOTBALL_TRACKER = os.path.join(_HERE, "bytetrack_football.yaml")
_BOTSORT_TRACKER = os.path.join(_HERE, "botsort_football.yaml")
DEFAULT_TRACKER = _FOOTBALL_TRACKER if os.path.exists(_FOOTBALL_TRACKER) else "bytetrack.yaml"


def _resolve_tracker(name: str) -> str:
    """Map a convenient keyword to a tracker config path.

    'bytetrack'/'football' -> tuned ByteTrack (fast, default)
    'botsort'/'reid'       -> tuned BoT-SORT + ReID + GMC (handles pans, slower)
    'stock'                -> Ultralytics stock bytetrack.yaml
    anything else is returned unchanged (an explicit path or builtin name).
    """
    key = (name or "").strip().lower()
    if key in ("bytetrack", "football", "bytetrack_football", "bytetrack-football"):
        return _FOOTBALL_TRACKER if os.path.exists(_FOOTBALL_TRACKER) else "bytetrack.yaml"
    if key in ("botsort", "reid", "botsort_football", "botsort-football"):
        return _BOTSORT_TRACKER if os.path.exists(_BOTSORT_TRACKER) else "botsort.yaml"
    if key == "stock":
        return "bytetrack.yaml"
    return name

DEFAULT_OUTPUT_VIDEO = os.path.join("outputs", "annotated.mp4")
DEFAULT_DETECTIONS_CSV = os.path.join("outputs", "detections.csv")
DEFAULT_BALL_CSV = os.path.join("outputs", "ball.csv")

# Confidence floor. 0.35 is a broadcast-friendly default: 0.25 lets in a lot
# of crowd / low-quality boxes that inflate the track-ID count.
DEFAULT_CONF = 0.35

# COCO class indices. YOLO is a generic detector here; it knows nothing about
# football -- "sports ball" is class 32 and is tiny/often-missed on wide shots.
PERSON_CLASS_ID = 0
BALL_CLASS_ID = 32

CSV_HEADER = [
    "frame",
    "timestamp_seconds",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]

# Ball detections go to their own CSV so the person detections schema is
# unchanged (the ball is not a player and must not pollute per-track stats).
BALL_CSV_HEADER = ["frame", "timestamp_seconds", "confidence", "cx", "cy", "x1", "y1", "x2", "y2"]


def select_device(requested: str | None) -> str:
    """Resolve the compute device.

    ``requested`` may be ``"cpu"``, a CUDA index like ``"0"``, or ``None``
    (auto). Auto picks CUDA when PyTorch reports it available, else CPU. We
    never assume CUDA just because an NVIDIA GPU exists -- the PyTorch build
    must actually expose it.
    """
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:  # torch missing or broken -> safe CPU fallback
        pass
    return "cpu"


def _draw_box(frame, x1, y1, x2, y2, label):
    """Draw one bounding box with a readable label onto ``frame`` in place."""
    color = (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(y1 - th - baseline - 2, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 2, top + th + baseline + 2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 1, top + th + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _encoder_works(fourcc_name: str, fps: float, width: int, height: int) -> bool:
    """Probe whether an encoder can actually write frames.

    ``cv2.VideoWriter.isOpened()`` can return True even when the underlying
    FFmpeg encoder failed to initialize (e.g. H.264 when OpenH264 is missing),
    after which every ``write()`` is silently dropped. To avoid shipping a
    broken file we write a couple of frames to a throwaway file and confirm it
    ends up non-trivially sized.
    """
    import tempfile

    import numpy as np

    probe_path = os.path.join(
        tempfile.gettempdir(), f"faa_probe_{fourcc_name}_{os.getpid()}.mp4"
    )
    fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
    writer = cv2.VideoWriter(probe_path, fourcc, fps, (width, height))
    ok = writer.isOpened()
    if ok:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(3):
            writer.write(blank)
    writer.release()
    valid = ok and os.path.exists(probe_path) and os.path.getsize(probe_path) > 1024
    try:
        if os.path.exists(probe_path):
            os.remove(probe_path)
    except OSError:
        pass
    return valid


def _open_writer(output_path: str, fps: float, width: int, height: int):
    """Create a cv2.VideoWriter, preferring browser-friendly H.264.

    Each candidate codec is probed first (see :func:`_encoder_works`) so we
    never return a writer whose encoder silently drops frames. 'avc1' (H.264)
    plays inline in browsers but needs OpenH264 in the OpenCV build; 'mp4v' is
    broadly available but some browsers will not play it inline -- the README
    documents an optional FFmpeg re-encode for that case.
    """
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for fourcc_name in ("avc1", "mp4v"):
        if not _encoder_works(fourcc_name, fps, width, height):
            continue
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, fourcc_name
        writer.release()
    raise RuntimeError(
        f"Could not open a working VideoWriter for {output_path}. "
        "No usable mp4 encoder (avc1/mp4v) was found in this OpenCV build."
    )


def _drop_static_ball(ball_by_frame, frac=0.35, radius=18):
    """Remove a static ball cluster (a persistent false positive).

    A real ball moves; a "ball" detected at essentially the same pixel across a
    large fraction of frames (e.g. a pitch marking, logo, or camera artifact) is
    a false positive. If the modal position (binned to ``radius`` px) accounts
    for more than ``frac`` of detections, every detection within ``radius`` of
    it is dropped. Returns the filtered dict.
    """
    if not ball_by_frame:
        return ball_by_frame
    from collections import Counter

    def center(v):
        _s, x1, y1, x2, y2 = v
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    cells = Counter((center(v)[0] // radius, center(v)[1] // radius) for v in ball_by_frame.values())
    (mcx, mcy), mcount = cells.most_common(1)[0]
    if mcount / len(ball_by_frame) <= frac:
        return ball_by_frame
    hot_x, hot_y = mcx * radius + radius // 2, mcy * radius + radius // 2
    kept = {}
    for f, v in ball_by_frame.items():
        cx, cy = center(v)
        if abs(cx - hot_x) <= radius and abs(cy - hot_y) <= radius:
            continue  # part of the static false-positive cluster
        kept[f] = v
    return kept


def ball_class_id(names):
    """Support a single-class ball model and the regular COCO detector."""
    for index, name in names.items():
        if name.lower().strip() in {"ball", "sports ball", "football", "soccer ball"}:
            return index
    raise ValueError("Selected detector has no ball class")


def _detect_ball_pass(model, meta, ball_conf, imgsz, device, max_frames):
    """Keep up to ten scored candidates per frame for later association."""
    ball_by_frame = {}
    stream = model.predict(
        source=meta.path,
        classes=[ball_class_id(model.names)],
        conf=ball_conf,
        imgsz=imgsz,
        device=device,
        stream=True,
        verbose=False,
    )
    for frame_index, result in enumerate(stream):
        if max_frames is not None and frame_index >= max_frames:
            break
        b = result.boxes
        if b is None or len(b) == 0:
            continue
        xyxy = b.xyxy.cpu().numpy()
        confs = b.conf.cpu().numpy()
        ball_by_frame[frame_index] = [
            (float(confs[k]), *map(int, xyxy[k]))
            for k in confs.argsort()[::-1][:10]
        ]
    return ball_by_frame


def analyze_video(
    input_path: str,
    model_path: str = DEFAULT_MODEL,
    tracker: str = DEFAULT_TRACKER,
    output_video: str = DEFAULT_OUTPUT_VIDEO,
    detections_csv: str = DEFAULT_DETECTIONS_CSV,
    conf: float = DEFAULT_CONF,
    imgsz: int = 640,
    device: str | None = None,
    max_frames: int | None = None,
    min_box_height: int = 0,
    min_box_area: int = 0,
    roi_mode: str = "none",
    roi_dilate_frac: float = 0.03,
    detect_ball: bool = False,
    ball_csv: str = DEFAULT_BALL_CSV,
    ball_conf: float | None = None,
    ball_model: str | None = None,
    ball_motion: bool = True,
    compensate_camera: bool = False,
) -> dict:
    """Run the full detect+track pipeline over ``input_path``.

    Returns a summary dict. Raises ``VideoValidationError`` for bad input and
    ``RuntimeError`` for encoder problems. All video/CSV resources are
    released even if an exception is raised partway through.
    """
    # Validate + read metadata first so we fail fast on bad input.
    meta = read_video_metadata(input_path)
    if meta.fps_fallback_used:
        print(
            f"[analyze] WARNING: no valid FPS in '{input_path}'. "
            f"Using documented fallback {meta.fps} fps for timestamps and output."
        )

    resolved_device = select_device(device)
    tracker = _resolve_tracker(tracker)
    print(f"[analyze] Input           : {meta.path}")
    print(f"[analyze] Resolution      : {meta.width}x{meta.height}")
    print(f"[analyze] Source FPS      : {meta.fps}")
    print(f"[analyze] Reported frames : {meta.frame_count}")
    print(f"[analyze] Duration (s)    : {meta.duration_seconds:.2f}")
    print(f"[analyze] Device          : {resolved_device}")
    print(f"[analyze] Model           : {model_path}")
    print(f"[analyze] Tracker         : {tracker}")
    print(f"[analyze] Conf / imgsz    : {conf} / {imgsz}")
    if min_box_height or min_box_area:
        print(f"[analyze] Min box h / area : {min_box_height}px / {min_box_area}px^2")
    print(f"[analyze] Pitch ROI       : {roi_mode}")
    print(f"[analyze] Detect ball     : {detect_ball}")

    # Import ultralytics lazily so that importing this module (e.g. in tests
    # that only touch helpers) does not require the heavy dependency.
    from ultralytics import YOLO

    model = YOLO(model_path)

    frames_processed = 0
    detections_written = 0
    detections_filtered = 0
    detections_roi_filtered = 0
    frames_with_detections = 0
    cuts_detected = 0
    balls_written = 0
    prev_hist = None
    start = time.time()
    use_roi = roi_mode == "green"

    # Ball detection runs as a SEPARATE low-confidence predict pass. The ball is
    # tiny and low-confidence; the player tracker's high thresholds would drop it
    # entirely, and it should not be tracked as a player anyway. This fills a
    # frame_index -> (score, x1, y1, x2, y2) map and writes ball.csv.
    ball_by_frame = {}
    if detect_ball:
        ball_by_frame = _detect_ball_pass(
            YOLO(ball_model) if ball_model else model, meta,
            0.15 if ball_conf is None else ball_conf, imgsz, resolved_device, max_frames
        )
        raw_balls = len(ball_by_frame)
        if not ball_motion:
            ball_by_frame = _drop_static_ball({i: boxes[0] for i, boxes in ball_by_frame.items()})
        dropped = raw_balls - len(ball_by_frame)
        note = f" ({dropped} dropped as a static false positive)" if dropped else ""
        print(f"[analyze] Ball pass        : {raw_balls} raw candidate frame(s){note}")

    with ExitStack() as stack:
        csv_dir = os.path.dirname(detections_csv)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        csv_file = stack.enter_context(open(detections_csv, "w", newline=""))
        writer_csv = csv.writer(csv_file)
        writer_csv.writerow(CSV_HEADER)

        tracker_ball = None
        if detect_ball and ball_motion:
            camera_motion = CameraMotion() if compensate_camera else None
            tracker_ball = BallMotion(meta.width, meta.height, 0.15 if ball_conf is None else ball_conf)
            prediction_path = os.path.splitext(ball_csv)[0] + "_predictions.csv"
            os.makedirs(os.path.dirname(prediction_path) or ".", exist_ok=True)
            prediction_writer = csv.writer(stack.enter_context(open(prediction_path, "w", newline="")))
            prediction_writer.writerow(["frame","timestamp_seconds","cx","cy"])
        ball_writer = None
        if detect_ball:
            ball_dir = os.path.dirname(ball_csv)
            if ball_dir:
                os.makedirs(ball_dir, exist_ok=True)
            ball_file = stack.enter_context(open(ball_csv, "w", newline=""))
            ball_writer = csv.writer(ball_file)
            ball_writer.writerow(BALL_CSV_HEADER)

        video_writer, fourcc_used = _open_writer(
            output_video, meta.fps, meta.width, meta.height
        )
        stack.callback(video_writer.release)
        print(f"[analyze] Output codec    : {fourcc_used}")

        # Streaming inference: Ultralytics reads and yields one frame at a
        # time, keeping tracker state across the single source. classes=[0]
        # restricts detections to people.
        results = model.track(
            source=meta.path,
            stream=True,
            persist=True,
            tracker=tracker,
            classes=[PERSON_CLASS_ID],
            conf=conf,
            imgsz=imgsz,
            device=resolved_device,
            verbose=False,
        )

        try:
            for frame_index, result in enumerate(results):
                if max_frames is not None and frame_index >= max_frames:
                    break

                frame = result.orig_img
                if frame is None:
                    continue
                # Guard against a frame whose size differs from metadata
                # (rare, but a VideoWriter will silently drop mismatches).
                if (frame.shape[1], frame.shape[0]) != (meta.width, meta.height):
                    frame = cv2.resize(frame, (meta.width, meta.height))

                timestamp = frame_index / meta.fps if meta.fps > 0 else 0.0

                # Shot-cut diagnostic: flag abrupt scene changes (not pans).
                cur_hist = shots.frame_hsv_hist(frame)
                cut = shots.is_cut(prev_hist, cur_hist)
                if cut:
                    cuts_detected += 1
                prev_hist = cur_hist

                players = []
                if tracker_ball is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    transform = None
                    if camera_motion is not None:
                        people = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
                        transform = camera_motion.step(frame, people, cut)

                # Pitch ROI: build a per-frame field mask so we can drop
                # detections off the grass (crowd / touchline staff).
                pitch_mask = None
                if use_roi:
                    pitch_mask = pitch.build_pitch_mask(frame, dilate_frac=roi_dilate_frac)
                    contour = pitch.pitch_contour(pitch_mask)
                    if contour is not None:
                        cv2.polylines(frame, [contour], True, (0, 255, 255), 2)

                boxes = result.boxes
                frame_had_detection = False

                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    ids = (
                        boxes.id.cpu().numpy()
                        if boxes.id is not None
                        else [None] * len(xyxy)
                    )

                    for (x1, y1, x2, y2), score, tid in zip(xyxy, confs, ids):
                        xi1, yi1, xi2, yi2 = (int(x1), int(y1), int(x2), int(y2))
                        box_h = yi2 - yi1
                        box_area = max(xi2 - xi1, 0) * max(box_h, 0)
                        # Drop tiny boxes (distant spectators / noise) that
                        # otherwise inflate the detection and track-ID counts.
                        if (min_box_height and box_h < min_box_height) or (
                            min_box_area and box_area < min_box_area
                        ):
                            detections_filtered += 1
                            continue
                        # Drop detections whose feet are off the pitch.
                        if use_roi and not pitch.feet_on_pitch(
                            pitch_mask, xi1, yi1, xi2, yi2
                        ):
                            detections_roi_filtered += 1
                            continue
                        players.append((xi1,yi1,xi2,yi2))
                        frame_had_detection = True
                        track_id = "" if tid is None else int(tid)
                        label = f"ID {track_id}" if track_id != "" else "no-id"
                        _draw_box(frame, xi1, yi1, xi2, yi2, label)
                        writer_csv.writerow(
                            [
                                frame_index,
                                round(float(timestamp), 4),
                                track_id,
                                round(float(score), 4),
                                xi1,
                                yi1,
                                xi2,
                                yi2,
                            ]
                        )
                        detections_written += 1

                # Ball (from the separate pass): keep only if on the pitch. A
                # real ball is on the grass; a detection off the pitch (e.g. a
                # fixed false positive on the ad boards) is rejected by the ROI.
                if tracker_ball is not None:
                    candidates = ball_by_frame.get(frame_index, [])
                    if use_roi:
                        candidates = [b for b in candidates if pitch.feet_on_pitch(pitch_mask, *b[1:])]
                    ball, predicted = tracker_ball.step(timestamp, candidates, cut,
                                                        camera=transform, players=players, frame=gray)
                    if predicted is not None:
                        px, py = predicted
                        prediction_writer.writerow([frame_index, round(timestamp, 4), px, py])
                        cv2.circle(frame, predicted, 10, (255, 220, 0), 1)
                        cv2.putText(frame, "predicted", (px, py-12),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 220, 0), 1)
                else:
                    ball = ball_by_frame.get(frame_index)
                if ball is not None:
                    bscore, bx1, by1, bx2, by2 = ball
                    bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
                    on_pitch = (not use_roi) or pitch.feet_on_pitch(
                        pitch_mask, bx1, by1, bx2, by2
                    )
                    if on_pitch:
                        cv2.circle(frame, (bcx, bcy), max(6, bx2 - bx1), (0, 165, 255), 2)
                        cv2.putText(frame, "ball", (bx1, max(0, by1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2, cv2.LINE_AA)
                        if ball_writer is not None:
                            ball_writer.writerow(
                                [frame_index, round(float(timestamp), 4), round(float(bscore), 4),
                                 bcx, bcy, bx1, by1, bx2, by2]
                            )
                            balls_written += 1

                if frame_had_detection:
                    frames_with_detections += 1

                video_writer.write(frame)
                frames_processed += 1

                if frames_processed % 25 == 0:
                    elapsed = time.time() - start
                    eff_fps = frames_processed / elapsed if elapsed > 0 else 0.0
                    total = meta.frame_count if meta.frame_count > 0 else "?"
                    print(
                        f"[analyze] frame {frames_processed}/{total} | "
                        f"elapsed {elapsed:5.1f}s | {eff_fps:5.1f} fps | "
                        f"{detections_written} detections",
                        flush=True,
                    )
        except Exception as exc:  # ensure we report, resources freed by ExitStack
            print(f"[analyze] ERROR during processing: {exc}")
            raise

    elapsed = time.time() - start
    eff_fps = frames_processed / elapsed if elapsed > 0 else 0.0

    summary = {
        "input": meta.path,
        "width": meta.width,
        "height": meta.height,
        "frames_processed": frames_processed,
        "frames_with_detections": frames_with_detections,
        "detections_written": detections_written,
        "detections_filtered": detections_filtered,
        "detections_roi_filtered": detections_roi_filtered,
        "cuts_detected": cuts_detected,
        "balls_written": balls_written,
        "elapsed_seconds": round(elapsed, 2),
        "effective_fps": round(eff_fps, 2),
        "device": resolved_device,
        "output_video": os.path.abspath(output_video),
        "detections_csv": os.path.abspath(detections_csv),
        "fps_fallback_used": meta.fps_fallback_used,
    }

    print("\n=== Analysis complete ===")
    print(f"  Frames processed        : {frames_processed}")
    print(f"  Frames with detections  : {frames_with_detections}")
    print(f"  Detection rows written  : {detections_written}")
    if min_box_height or min_box_area:
        print(f"  Detections filtered out : {detections_filtered} (too small)")
    if use_roi:
        print(f"  Detections off-pitch    : {detections_roi_filtered} (removed by ROI)")
    print(f"  Hard camera cuts        : {cuts_detected} (IDs cannot persist across these)")
    if detect_ball:
        pct = (100 * balls_written / frames_processed) if frames_processed else 0.0
        print(f"  Ball detected in frames : {balls_written} ({pct:.0f}% of frames)")
    print(f"  Elapsed                 : {elapsed:.2f}s")
    print(f"  Effective FPS           : {eff_fps:.2f}")
    print(f"  Annotated video         : {summary['output_video']}")
    print(f"  Detections CSV          : {summary['detections_csv']}")
    print(
        "\n[analyze] Reminder: track IDs are tracker labels, not verified "
        "player identities."
    )
    return summary


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect and track people in a football match clip. Supply your own "
            "video file; this tool never downloads match footage."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input video (e.g. videos/sample_match.mp4).",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO weights (default: yolo11n.pt).")
    parser.add_argument(
        "--tracker",
        default=DEFAULT_TRACKER,
        help="Tracker: keyword 'bytetrack' (tuned ByteTrack, fast default), "
        "'botsort' (BoT-SORT+ReID+GMC, better across pans, slower), 'stock', "
        "or a path to a tracker .yaml.",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_VIDEO, help="Annotated MP4 output path.")
    parser.add_argument("--detections-csv", default=DEFAULT_DETECTIONS_CSV, help="Detections CSV output path.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help=f"Confidence threshold (default: {DEFAULT_CONF}). Raise to cut crowd/false boxes.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640). Try 1280 for small/distant players.")
    parser.add_argument(
        "--min-box-height",
        type=int,
        default=0,
        help="Discard detections shorter than this many pixels (0 = off). Helps drop distant spectators.",
    )
    parser.add_argument(
        "--min-box-area",
        type=int,
        default=0,
        help="Discard detections smaller than this area in pixels^2 (0 = off).",
    )
    parser.add_argument(
        "--roi-mode",
        choices=("none", "green"),
        default="none",
        help="Pitch region-of-interest: 'green' keeps only detections whose feet "
        "are on the auto-detected grass field (excludes crowd/touchline staff). "
        "Default 'none'.",
    )
    parser.add_argument(
        "--roi-dilate-frac",
        type=float,
        default=0.03,
        help="How far to extend the pitch mask past the grass edge, as a fraction "
        "of frame height (keeps sideline players). Default 0.03.",
    )
    parser.add_argument(
        "--detect-ball",
        action="store_true",
        help="Also detect the ball (COCO class 32) -> outputs/ball.csv. Tiny/often "
        "missed on wide shots; experimental.",
    )
    parser.add_argument("--compensate-camera", action="store_true", help="Experimental pan and zoom correction.")
    parser.add_argument("--no-ball-motion", action="store_true", help="Use legacy frame-wise selection.")
    parser.add_argument("--ball-model", help="Separate detector weights for --detect-ball.")
    parser.add_argument("--ball-csv", default=DEFAULT_BALL_CSV, help="Ball detections CSV output path.")
    parser.add_argument(
        "--ball-conf",
        type=float,
        default=None,
        help="Separate (lower) confidence for the ball, e.g. 0.15. The ball is "
        "rarely caught at the person threshold on wide shots. Persons still use --conf.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device: 'cpu', a CUDA index like '0', or omit for auto-detect.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process at most this many frames (useful for a quick first test).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        analyze_video(
            input_path=args.input,
            model_path=args.model,
            tracker=args.tracker,
            output_video=args.output,
            detections_csv=args.detections_csv,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            max_frames=args.max_frames,
            min_box_height=args.min_box_height,
            min_box_area=args.min_box_area,
            roi_mode=args.roi_mode,
            roi_dilate_frac=args.roi_dilate_frac,
            detect_ball=args.detect_ball,
            ball_csv=args.ball_csv,
            ball_conf=args.ball_conf,
            ball_model=args.ball_model,
            ball_motion=not args.no_ball_motion,
            compensate_camera=args.compensate_camera,
        )
    except VideoValidationError as exc:
        print(f"[analyze] Invalid input: {exc}")
        print(
            "[analyze] Provide a readable video, e.g.:\n"
            "    python src/analyze_video.py --input videos/your_clip.mp4"
        )
        return 2
    except FileNotFoundError as exc:
        # Most commonly a missing model weights file that could not be fetched.
        print(f"[analyze] File not found: {exc}")
        return 3
    except Exception as exc:
        print(f"[analyze] Unexpected error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
