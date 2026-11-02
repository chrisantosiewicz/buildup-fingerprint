"""SkillCorner tracking through kloppy, returning the same tables as `tracking.load_tracking`.

kloppy (BSD-3, PySport) has a SkillCorner tracking deserializer for the open-data jsonl. This module
converts its TrackingDataset into our two tables, so the rest of the package can switch loaders
without other changes:

  players: frame, player_id, x, y, is_detected
  frames:  frame, period, ball_x, ball_y, ball_z, ball_detected, possession_group, n_players

The one gap (kloppy 3.19.1): the deserializer does not keep SkillCorner's `is_detected` flag for
players or the ball (`other_data` is empty), and every feature that trusts a distance checks that
flag. So by default the flags are read from the raw file in a second, light pass and joined on
(frame, player_id). `scripts/tracking_parity.py` checks that this loader and ours agree on all 20
open-data matches. Keeping the flag in `PlayerData.other_data` is a small upstream change we propose
to kloppy.

Coordinates are left in SkillCorner's own system (metres, origin at the centre spot, not flipped
per team), exactly like `tracking.load_tracking`. Use `tracking.attack_sign` to orient them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking import tracking_path


def _meta_path(data_dir: str | Path, match_id: int) -> Path:
    return Path(data_dir) / "matches" / str(match_id) / f"{match_id}_match.json"


def detection_flags(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Only the is_detected flags from the raw jsonl: (players: frame, player_id, is_detected; ball: frame, ball_detected)."""
    p_rows, b_rows = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["period"] is None:
                continue
            fr = d["frame"]
            b_rows.append((fr, d["ball_data"].get("is_detected")))
            p_rows.extend((fr, pl["player_id"], pl["is_detected"]) for pl in d["player_data"])
    return (pd.DataFrame(p_rows, columns=["frame", "player_id", "is_detected"]),
            pd.DataFrame(b_rows, columns=["frame", "ball_detected"]))


def load_tracking_kloppy(data_dir: str | Path, match_id: int, detection: bool = True,
                         limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one match with kloppy and return (players, frames) in our layout.

    detection: join SkillCorner's is_detected flags from the raw file (kloppy drops them).
               With False, is_detected and ball_detected are missing (NaN).
    limit:     passed to kloppy, for quick checks.
    """
    from kloppy import skillcorner  # imported here so the native loader works without it

    ds = skillcorner.load(meta_data=str(_meta_path(data_dir, match_id)),
                          raw_data=str(tracking_path(data_dir, match_id)),
                          coordinates="skillcorner", include_empty_frames=True, limit=limit)
    home = ds.metadata.teams[0].team_id
    p_rows, f_rows = [], []
    for fr in ds.frames:
        if fr.period is None:
            continue
        b = fr.ball_coordinates
        owner = fr.ball_owning_team
        group = None if owner is None else ("home team" if owner.team_id == home else "away team")
        f_rows.append((fr.frame_id, fr.period.id, getattr(b, "x", np.nan), getattr(b, "y", np.nan),
                       getattr(b, "z", np.nan), group, len(fr.players_data)))
        p_rows.extend((fr.frame_id, int(p.player_id), d.coordinates.x, d.coordinates.y)
                      for p, d in fr.players_data.items() if d.coordinates is not None)
    frames = pd.DataFrame(f_rows, columns=["frame", "period", "ball_x", "ball_y", "ball_z",
                                           "possession_group", "n_players"])
    players = pd.DataFrame(p_rows, columns=["frame", "player_id", "x", "y"])
    if detection:
        pdet, bdet = detection_flags(tracking_path(data_dir, match_id))
        players = players.merge(pdet, on=["frame", "player_id"], how="left")
        frames = frames.merge(bdet, on="frame", how="left")
    else:
        players["is_detected"] = np.nan
        frames["ball_detected"] = np.nan
    frames = frames[["frame", "period", "ball_x", "ball_y", "ball_z", "ball_detected", "possession_group", "n_players"]]
    return players, frames
