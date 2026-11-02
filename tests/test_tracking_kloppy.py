"""kloppy loader vs our own parser, on a tiny synthetic match written in SkillCorner's open-data format.

No real data is needed (or committed). The full parity check on the 20 real matches is
scripts/tracking_parity.py.
"""
import json

import numpy as np
import pandas as pd
import pytest

from buildup.tracking import MatchTracking, load_tracking, tracking_path

pytest.importorskip("kloppy")
from buildup.tracking_kloppy import load_tracking_kloppy  # noqa: E402

MATCH = 999


def _player(pid, team, num, role="CM"):
    return {"id": pid, "trackable_object": pid + 1, "team_id": team, "number": num, "first_name": "Test",
            "last_name": f"Player{pid}", "short_name": f"T. Player{pid}", "start_time": "00:00:00", "end_time": None,
            "player_role": {"id": 1 if role == "GK" else 9, "acronym": role, "name": role, "position_group": "Midfield"}}


def write_match(root):
    d = root / "matches" / str(MATCH)
    d.mkdir(parents=True)
    players = [_player(10, 1, 1, "GK"), _player(11, 1, 8), _player(20, 2, 1, "GK"), _player(21, 2, 9)]
    meta = {"id": MATCH, "home_team_score": 1, "away_team_score": 0, "date_time": "2025-01-01T10:00:00Z",
            "home_team": {"id": 1, "name": "Home FC", "short_name": "Home", "acronym": "HOM"},
            "away_team": {"id": 2, "name": "Away FC", "short_name": "Away", "acronym": "AWY"},
            "home_team_coach": None, "away_team_coach": None, "referees": [], "players": players,
            "home_team_side": ["left_to_right", "right_to_left"], "ball": {"trackable_object": 55},
            "pitch_length": 105, "pitch_width": 68}
    (d / f"{MATCH}_match.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(0)
    lines = [{"frame": 0, "timestamp": None, "period": None, "ball_data": {"x": None, "y": None, "z": None, "is_detected": None},
              "possession": {"player_id": None, "group": None}, "player_data": []}]
    for fr in range(1, 41):
        period = 1 if fr <= 20 else 2
        t = (fr - 1 if period == 1 else fr - 21) / 10
        ts = f"00:{int(t // 60) + (45 if period == 2 else 0):02d}:{t % 60:05.2f}"
        group = [None, "home team", "away team"][fr % 3]
        pdata = [{"player_id": p["id"], "x": round(float(rng.uniform(-50, 50)), 2), "y": round(float(rng.uniform(-30, 30)), 2),
                  "is_detected": bool(rng.random() > 0.3)} for p in players if not (fr == 7 and p["id"] == 21)]
        ball = {"x": round(float(rng.uniform(-50, 50)), 2), "y": round(float(rng.uniform(-30, 30)), 2), "z": 0.1,
                "is_detected": bool(fr % 4)}
        lines.append({"frame": fr, "timestamp": ts, "period": period, "ball_data": ball,
                      "possession": {"player_id": None, "group": group}, "player_data": pdata})
    (d / f"{MATCH}_tracking_extrapolated.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    return root


@pytest.fixture
def data_dir(tmp_path):
    return write_match(tmp_path)


def test_same_tables(data_dir):
    p0, f0 = load_tracking(tracking_path(data_dir, MATCH))
    p1, f1 = load_tracking_kloppy(data_dir, MATCH)
    key = ["frame", "player_id"]
    pd.testing.assert_frame_equal(p0.sort_values(key).reset_index(drop=True),
                                  p1[p0.columns].sort_values(key).reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(f0.sort_values("frame").reset_index(drop=True),
                                  f1[f0.columns].sort_values("frame").reset_index(drop=True), check_dtype=False)
    assert len(f1) == 40 and (p1["frame"] == 7).sum() == 3  # a missing player stays missing


def test_detection_flags_come_from_raw(data_dir):
    p, f = load_tracking_kloppy(data_dir, MATCH, detection=False)
    assert p["is_detected"].isna().all() and f["ball_detected"].isna().all()
    p, f = load_tracking_kloppy(data_dir, MATCH)
    assert set(p["is_detected"].unique()) == {True, False}


def test_match_tracking_loaders_agree(data_dir):
    a, b = MatchTracking(data_dir, MATCH, loader="kloppy"), MatchTracking(data_dir, MATCH, loader="native")
    sa, sb = a.snapshot(25, team_id=1, period=2), b.snapshot(25, team_id=1, period=2)
    cols = ["player_id", "x_rel", "y_rel", "is_detected", "team", "goal_side"]
    pd.testing.assert_frame_equal(sa[cols].sort_values("player_id").reset_index(drop=True),
                                  sb[cols].sort_values("player_id").reset_index(drop=True), check_dtype=False)
    with pytest.raises(ValueError):
        MatchTracking(data_dir, MATCH, loader="other")
