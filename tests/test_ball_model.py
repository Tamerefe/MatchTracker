import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze_video import ball_class_id
from run_pipeline import _parse_args


def test_ball_class_mapping():
    assert ball_class_id({0:"person",32:"sports ball"}) == 32
    assert ball_class_id({0:"ball"}) == 0
    with pytest.raises(ValueError):
        ball_class_id({0:"person"})


def test_separate_detector():
    args = _parse_args(["--input","videos/match1.mp4","--model","yolo11s.pt",
                        "--detect-ball","--ball-model","models/matchtracker_ball_v1.pt"])
    assert args.detect_ball and args.model == "yolo11s.pt"
    assert args.ball_model == "models/matchtracker_ball_v1.pt"
