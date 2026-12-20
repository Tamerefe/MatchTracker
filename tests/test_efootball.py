import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import efootball as ef


def test_blank_transition_is_not_stats():
    assert ef.panel(np.full((1080, 1920), 255, np.uint8)) is None


def test_hud_score_and_hidden_score():
    frame = np.zeros((1080, 1920), np.uint8)
    assert ef.score(frame) is None
    for x, digit in [(224, 2), (273, 4)]:
        frame[74:118, x:x+44] = 220
        frame[84:109, x+12:x+30] = (~ef.DIGITS[digit]) * 220
    assert ef.score(frame) == (2, 4)


def test_two_digit_cell():
    mask = np.zeros((30, 50), np.uint8)
    for x, digit in [(5, 6), (22, 7)]:
        mask[5:24, x:x+14] = cv2.resize(ef.DIGITS[digit].astype(np.uint8), (14, 19))
    assert ef.number(mask, 19) == 67


def test_missing_radar():
    from ef_radar import radar
    assert radar(np.zeros((175, 280, 3), np.uint8)) is None


def test_filter_radar_at_half_size(tmp_path):
    import pandas as pd
    from ef_radar import filter_camera
    data = pd.DataFrame({"team": ["A", "B"], "ball_cx": [480, 480], "ball_cy": [475, 240]})
    data.to_csv(tmp_path / "possession.csv", index=False)
    filter_camera(tmp_path, 960, 540)
    assert pd.read_csv(tmp_path / "possession_no_radar.csv").team.tolist() == ["B"]
    assert len(pd.read_csv(tmp_path / "possession.csv")) == 2
