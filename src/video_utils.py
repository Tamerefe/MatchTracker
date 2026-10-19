"""Video validation and metadata helpers.

These functions intentionally keep OpenCV usage isolated so that the rest of
the application (and the tests) can reason about plain Python data structures.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict

import cv2

# When a video file reports no usable FPS metadata we fall back to this value.
# It is a documented assumption rather than a measured property of the clip;
# every timestamp derived from it inherits that assumption.
DEFAULT_FALLBACK_FPS = 25.0


@dataclass
class VideoMetadata:
    """Basic properties read from a video container.

    Attributes
    ----------
    path:
        Absolute path to the source video.
    fps:
        Frames per second actually used for timestamp math. Equal to the
        container's reported FPS when that value is valid, otherwise
        ``fps_fallback_used`` is True and this holds ``DEFAULT_FALLBACK_FPS``.
    width, height:
        Frame dimensions in pixels.
    frame_count:
        Frame count reported by the container. May be 0 or approximate for
        some streams; treat as a hint, not a guarantee.
    duration_seconds:
        ``frame_count / fps`` when both are known, else 0.0.
    fps_fallback_used:
        True when the container reported no usable FPS and the fallback was
        substituted.
    """

    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float
    fps_fallback_used: bool

    def as_dict(self) -> dict:
        return asdict(self)


class VideoValidationError(Exception):
    """Raised when a video path is missing, empty, or cannot be opened."""


def validate_video_path(path: str) -> str:
    """Validate that ``path`` points to a readable, non-empty file.

    Returns the path unchanged on success. Raises ``VideoValidationError``
    with an actionable message otherwise. This performs filesystem checks
    only; whether OpenCV can *decode* the file is verified by
    :func:`read_video_metadata`.
    """
    if path is None or str(path).strip() == "":
        raise VideoValidationError("No video path was provided.")
    if not os.path.exists(path):
        raise VideoValidationError(f"Video file does not exist: {path}")
    if not os.path.isfile(path):
        raise VideoValidationError(f"Path is not a file: {path}")
    if os.path.getsize(path) == 0:
        raise VideoValidationError(f"Video file is empty (0 bytes): {path}")
    return path


def _valid_fps(fps: float) -> bool:
    """A usable FPS is finite and strictly positive."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return False
    return fps > 0 and fps == fps and fps not in (float("inf"), float("-inf"))


def read_video_metadata(path: str, fallback_fps: float = DEFAULT_FALLBACK_FPS) -> VideoMetadata:
    """Open ``path`` with OpenCV and read basic metadata.

    Raises ``VideoValidationError`` if the file cannot be opened/decoded.
    The capture is always released before returning, including on error.
    """
    validate_video_path(path)

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise VideoValidationError(
                f"OpenCV could not open the video (unsupported codec or corrupt file): {path}"
            )

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise VideoValidationError(
                f"Video reports invalid dimensions ({width}x{height}): {path}"
            )

        if _valid_fps(raw_fps):
            fps = float(raw_fps)
            fallback_used = False
        else:
            fps = float(fallback_fps)
            fallback_used = True

        frame_count = max(frame_count, 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

        return VideoMetadata(
            path=os.path.abspath(path),
            fps=fps,
            width=width,
            height=height,
            frame_count=frame_count,
            duration_seconds=duration,
            fps_fallback_used=fallback_used,
        )
    finally:
        cap.release()


def frame_timestamp(frame_index: int, fps: float) -> float:
    """Return the timestamp in seconds for a 0-based ``frame_index``.

    Uses ``frame_index / fps``. Returns 0.0 when ``fps`` is not usable rather
    than raising, so callers never crash on bad metadata.
    """
    if not _valid_fps(fps):
        return 0.0
    return frame_index / float(fps)
