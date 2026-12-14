"""Every player's position at the moment of each pass, for the pass replay.

Usage:
    python scripts/decision_frames.py --data path/to/opendata/data --results outputs

Reads option_values.csv (one decision = one pass, with its tracking frame) and the raw tracking, and writes
decision_frames.parquet: one row per decision and player on the pitch, flipped so the passing team attacks
left to right (the same frame as the option table). `detected` is False where the player was off camera and
SkillCorner estimated the position.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buildup.io import load_match_meta
from buildup.tracking import attack_sign, player_table, tracking_path


def match_frames(data: Path, match_id: int, dec: pd.DataFrame) -> pd.DataFrame:
    meta = load_match_meta(data, match_id)
    want = dict(zip(dec["pass_frame"].astype(int), zip(dec["decision_id"], dec["team_id"], dec["period"])))
    rows = []
    with open(tracking_path(data, match_id), encoding="utf-8") as fh:
        for line in fh:
            fr = int(line[10:line.index(",")])
            if fr not in want:
                continue
            d = json.loads(line)
            did, team, period = want[fr]
            s = attack_sign(meta, int(team), int(period))
            for p in d["player_data"]:
                rows.append((did, p["player_id"], p["x"] * s, p["y"] * s, bool(p["is_detected"])))
    out = pd.DataFrame(rows, columns=["decision_id", "player_id", "x", "y", "detected"])
    pl = player_table(meta).set_index("player_id")
    out = out.join(pl[["team_id", "short_name", "number", "role"]], on="player_id")
    team_of = dec.set_index("decision_id")["team_id"]
    out["side"] = np.where(out["team_id"] == out["decision_id"].map(team_of), "attacking", "defending")
    return out.drop(columns=["team_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="outputs")
    args = ap.parse_args()
    data, R = Path(args.data), Path(args.results)
    o = pd.read_csv(R / "option_values.csv", low_memory=False,
                    usecols=["decision_id", "match_id", "period", "team_id", "pass_frame", "chosen"])
    dec = o[o["chosen"].astype(str).str.lower().isin(["true", "1", "1.0"])].drop_duplicates("decision_id")
    dec = dec.dropna(subset=["pass_frame"])
    parts = [match_frames(data, int(m), g) for m, g in dec.groupby("match_id")]
    out = pd.concat(parts, ignore_index=True)
    out["x"], out["y"] = out["x"].round(2), out["y"].round(2)
    out.to_parquet(R / "decision_frames.parquet", index=False)
    print(f"wrote decision_frames.parquet: {out['decision_id'].nunique():,} decisions, {len(out):,} player rows")


if __name__ == "__main__":
    main()
