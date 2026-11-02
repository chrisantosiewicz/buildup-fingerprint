"""Parity check: our hand-written tracking loader vs kloppy's SkillCorner deserializer.

For every match: same frames, same (frame, player) rows, positions within 1 cm, the same periods,
ball positions and possession groups, and the same is_detected flags. Writes tracking_parity.json.

Usage: python scripts/tracking_parity.py --data <opendata>/data --out outputs [--matches 2]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from buildup.io import list_match_ids
from buildup.tracking import load_tracking, tracking_path
from buildup.tracking_kloppy import load_tracking_kloppy

TOL = 0.01  # metres


def compare(data_dir: str, match_id: int) -> dict:
    t0 = time.time()
    p0, f0 = load_tracking(tracking_path(data_dir, match_id))
    t1 = time.time()
    p1, f1 = load_tracking_kloppy(data_dir, match_id)
    t2 = time.time()
    j = p0.merge(p1, on=["frame", "player_id"], how="outer", suffixes=("_o", "_k"), indicator=True)
    both = j[j["_merge"] == "both"]
    fj = f0.merge(f1, on="frame", how="outer", suffixes=("_o", "_k"), indicator=True)
    fb = fj[fj["_merge"] == "both"]

    def maxdiff(a, b):
        a, b = a.astype(float), b.astype(float)
        return float(np.nanmax((a - b).abs())) if len(a) else 0.0

    r = {
        "match_id": match_id, "seconds_ours": round(t1 - t0, 1), "seconds_kloppy": round(t2 - t1, 1),
        "frames_ours": len(f0), "frames_kloppy": len(f1), "frames_only_one_side": int((fj["_merge"] != "both").sum()),
        "player_rows_ours": len(p0), "player_rows_kloppy": len(p1),
        "player_rows_only_one_side": int((j["_merge"] != "both").sum()),
        "max_position_diff_m": max(maxdiff(both["x_o"], both["x_k"]), maxdiff(both["y_o"], both["y_k"])),
        "is_detected_mismatches": int((both["is_detected_o"] != both["is_detected_k"]).sum()),
        "period_mismatches": int((fb["period_o"] != fb["period_k"]).sum()),
        "max_ball_diff_m": max(maxdiff(fb[f"ball_{c}_o"], fb[f"ball_{c}_k"]) for c in "xyz"),
        "ball_missing_mismatches": int(sum((fb[f"ball_{c}_o"].isna() != fb[f"ball_{c}_k"].isna()).sum() for c in "xyz")),
        "possession_group_mismatches": int((fb["possession_group_o"].fillna("none") != fb["possession_group_k"].fillna("none")).sum()),
    }
    r["parity"] = (r["frames_only_one_side"] == 0 and r["player_rows_only_one_side"] == 0
                   and r["max_position_diff_m"] <= TOL and r["max_ball_diff_m"] <= TOL
                   and r["is_detected_mismatches"] == 0 and r["period_mismatches"] == 0
                   and r["ball_missing_mismatches"] == 0 and r["possession_group_mismatches"] == 0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--matches", type=int, default=None, help="only the first N matches")
    a = ap.parse_args()
    ids = list_match_ids(a.data)[: a.matches]
    rows = []
    for m in ids:
        rows.append(compare(a.data, m))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    import kloppy
    out = {"kloppy_version": kloppy.__version__, "tolerance_m": TOL, "matches": len(df),
           "matches_in_parity": int(df["parity"].sum()), "frames": int(df["frames_ours"].sum()),
           "player_rows": int(df["player_rows_ours"].sum()),
           "max_position_diff_m": float(df["max_position_diff_m"].max()),
           "seconds_ours_total": round(float(df["seconds_ours"].sum())), "seconds_kloppy_total": round(float(df["seconds_kloppy"].sum())),
           "note": "kloppy 3.19.1 drops SkillCorner's is_detected flags; tracking_kloppy joins them from the raw file.",
           "per_match": rows}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "tracking_parity.json").write_text(json.dumps(out, indent=1, default=str))
    print({k: v for k, v in out.items() if k != "per_match"})


if __name__ == "__main__":
    main()
