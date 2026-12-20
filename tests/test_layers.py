import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from football_engine import COLUMNS, analyze, transitions
from observations import pitch_point, camera


def sample(frames=8):
    rows = []
    for frame in range(frames):
        for kind, team, tid, x in [("player", "A", 1, 0), ("player", "A", 2, 4),
                                   ("ball", None, None, 0 if frame < 4 else 4)]:
            rows.append([frame, frame/25, 0, "test", kind, team, tid, x, 0, 1, .9])
    return pd.DataFrame(rows, columns=COLUMNS)


def test_same_team_and_rival():
    data = sample()
    assert transitions(analyze(data)).event.tolist() == ["pass_candidate"]
    data.loc[data.track_id == 2, "team"] = "B"
    assert transitions(analyze(data)).event.tolist() == ["turnover_candidate"]


def test_cuts_and_gaps():
    data = sample()
    data.loc[data.frame >= 4, "scene"] = 1
    assert transitions(analyze(data)).empty
    data.scene = 0
    data.loc[data.frame >= 4, "seconds"] += 2
    assert transitions(analyze(data)).empty


def test_unknown_distant_and_missing():
    data = sample()
    data.loc[data.kind == "ball", "x"] = 20
    assert analyze(data).team.isna().all()
    assert analyze(data[data.kind == "player"]).empty
    assert analyze(data[data.kind == "ball"]).team.isna().all()


def test_contested_and_mixed():
    data = sample()
    data.loc[data.track_id == 2, ["team", "x"]] = ["B", 0]
    assert analyze(data).team.isna().all()
    data.loc[0, "space"] = "pitch_m"
    with pytest.raises(ValueError):
        analyze(data)


def test_screen_filter_is_game_only(tmp_path):
    (tmp_path / "detections.csv").write_text(
        "frame,track_id,x1,y1,x2,y2,confidence\n0,1,1,10,5,20,.8\n")
    (tmp_path / "track_teams.csv").write_text("track_id,team\n1,Team 1\n")
    (tmp_path / "ball.csv").write_text("frame,cx,cy,confidence\n0,480,475,.7\n")
    assert len(camera(tmp_path, 540, 960, True)) == 1
    assert len(camera(tmp_path, 540, 960, False)) == 2
    bounds = tmp_path / "ball_bounds.csv"
    bounds.write_text("min_y,max_y\n0,0.83\n")
    assert len(camera(tmp_path, 540, 960, False)) == 1
    bounds.write_text("min_y,max_y\n1,0\n")
    with pytest.raises(ValueError):
        camera(tmp_path, 540, 960, False)


def test_radar_geometry():
    assert pitch_point(8, 8) == (0, 0)
    assert pitch_point(271, 163) == (105, 68)
