"""Layer 2. Source-independent proximity estimates from observation tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["frame", "seconds", "scene", "space", "kind", "team", "track_id",
           "x", "y", "reach", "confidence"]


def analyze(obs):
    """One ball per frame. Coordinates and player reach share the same unit."""
    if obs.space.nunique() > 1:
        raise ValueError("Mixed coordinate systems")
    keys = ["frame", "scene"]
    balls = obs[obs.kind == "ball"][keys + ["seconds", "x", "y"]]
    if balls.frame.duplicated().any():
        raise ValueError("Multiple ball observations in one frame")
    players = obs[(obs.kind == "player") & obs.team.notna() & (obs.reach > 0)]
    pairs = players.merge(balls[keys + ["x", "y"]], on=keys, suffixes=("", "_ball"))
    pairs["gap"] = np.hypot(pairs.x - pairs.x_ball, pairs.y - pairs.y_ball) / pairs.reach
    ranked = pairs.sort_values("gap").drop_duplicates(["frame", "team"])
    best = ranked.drop_duplicates("frame").copy()
    rivals = ranked[ranked.duplicated("frame")].drop_duplicates("frame").set_index("frame").gap
    margin = best.frame.map(rivals).fillna(np.inf) - best.gap
    best = best[(best.gap <= 1) & (margin >= .15)]
    contacts = balls.merge(best[["frame", "team", "track_id", "gap"]], on="frame", how="left")
    return contacts.sort_values("frame").reset_index(drop=True)


def transitions(contacts):
    """Require sustained evidence on both sides. Never bridge cuts or long gaps."""
    known = contacts.dropna(subset=["team", "track_id"])
    events = []
    previous = None
    run = []
    for row in known.itertuples(index=False):
        if run and (row.scene != run[-1].scene or row.seconds - run[-1].seconds > .22
                    or row.track_id != run[-1].track_id or row.team != run[-1].team):
            run = []
        run.append(row)
        if row.seconds - run[0].seconds < .08:
            continue
        if previous is not None and previous.scene == row.scene:
            dt = run[0].seconds - previous.seconds
            if (0 < dt <= 1.2 and previous.track_id != row.track_id
                    and previous.frame < run[0].frame):
                kind = "pass_candidate" if previous.team == row.team else "turnover_candidate"
                events.append((previous.frame, run[0].frame, round(run[0].seconds, 3),
                               kind, previous.team, row.team, previous.track_id, row.track_id))
        previous = row
    return pd.DataFrame(events, columns=["start_frame", "end_frame", "seconds", "event",
                                         "from_team", "to_team", "from_id", "to_id"])


def run(directory):
    directory = Path(directory)
    obs = pd.read_csv(directory / "observations.csv")
    contacts = analyze(obs)
    events = transitions(contacts)
    contacts.to_csv(directory / "contacts.csv", index=False)
    events.to_csv(directory / "events.csv", index=False)
    counts = contacts.team.value_counts()
    summary = dict(ball_frames=len(contacts), assigned=int(counts.sum()),
                   player_frames=obs.loc[obs.kind == "player", "frame"].nunique(),
                   pass_candidates=int((events.event == "pass_candidate").sum()),
                   turnover_candidates=int((events.event == "turnover_candidate").sum()))
    for team in sorted(obs.team.dropna().unique()):
        summary[team] = int(counts.get(team, 0))
    pd.DataFrame([summary]).to_csv(directory / "analysis_summary.csv", index=False)
    print(summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    run(parser.parse_args().directory)
