"""Add build-up tempo and off-ball run mix to player_fingerprint.csv and metric_reliability.csv.

  tempo_buildup     time on the ball (s) in build-up and create possessions
  run_behind_share  share of off-ball runs in behind or ahead of the ball   (all phases)
  run_short_share   share of runs coming short, dropping off or in support (all phases)
  run_wide_share    share of runs pulling wide, overlapping, underlapping or into the half-space

Same method as fingerprint.py: shrunk estimate within position (posterior), tier from
P(above position average), percentile within position, odd/even reliability.
Safe to rerun: replaces these columns and rows if they already exist.

Usage: python scripts/extra_traits.py --results outputs --data <opendata>/data
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from buildup.fingerprint import posterior, split_half, tier

RUNS = {"run_behind_share": ["behind", "run_ahead_of_the_ball"],
        "run_short_share": ["coming_short", "dropping_off", "support"],
        "run_wide_share": ["pulling_wide", "overlap", "underlap", "pulling_half_space"]}
LABELS = {"tempo_buildup": "Time on the ball in build-up (s)", "run_behind_share": "Runs in behind",
          "run_short_share": "Runs coming short", "run_wide_share": "Runs pulling wide"}


def load_runs(data_dir: str) -> pd.DataFrame:
    cols = {"match_id", "event_type", "event_subtype", "player_name", "team_shortname"}
    out = []
    for f in sorted(glob.glob(str(Path(data_dir) / "matches" / "*" / "*_dynamic_events.csv"))):
        e = pd.read_csv(f, low_memory=False, usecols=lambda c: c in cols)
        out.append(e[e["event_type"] == "off_ball_run"])
    r = pd.concat(out, ignore_index=True).rename(columns={"player_name": "player"})
    for k, subs in RUNS.items():
        r[k] = r["event_subtype"].isin(subs).astype(float)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs")
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    src = Path(a.results)
    fp = pd.read_csv(src / "player_fingerprint.csv", index_col="player")
    rel = pd.read_csv(src / "metric_reliability.csv")
    poss = pd.read_parquet(src / "possessions_style.parquet")
    pos = poss.groupby("player")["pos_group"].agg(lambda s: s.mode().iloc[0])
    pos.update(fp["pos_group"])

    b = poss[poss["team_in_possession_phase_type"].isin(["build_up", "create"]) & poss["duration"].notna()]
    r = load_runs(a.data)
    sources = {"tempo_buildup": (b, "duration", 15)}
    sources.update({k: (r, k, 10) for k in RUNS})

    new_cols, new_rows = [], []
    for key, (df, col, mh) in sources.items():
        df = df.assign(pos_group=df["player"].map(pos))
        df = df[df["pos_group"].notna()]
        s = posterior(df, col, min_half=mh)
        fp[key] = s["shrunk"].reindex(fp.index).round(5)
        fp[key + "_p_above"] = s["p_above_position"].reindex(fp.index).round(3)
        fp[key + "_tier"] = fp[key + "_p_above"].map(lambda p: tier(p) if pd.notna(p) else np.nan)
        fp[key + "_pct"] = fp.groupby("pos_group")[key].rank(pct=True).round(2)
        new_cols += [key, key + "_p_above", key + "_tier", key + "_pct"]
        mr = {m: i for i, m in enumerate(sorted(df["match_id"].unique()))}
        raw = split_half(df, col, "player", mr, mh, within=None)
        wp = split_half(df, col, "player", mr, mh)
        team = split_half(df, col, "team_shortname", mr, 1, within=None)
        new_rows.append({"metric": key, "label": LABELS[key], "kind": "style",
                         "player_r_raw": raw["split_half_r"], "player_r_within_position": wp["split_half_r"],
                         "player_reliability": wp["full_sample_reliability"], "players": wp["n"], "team_r": team["split_half_r"]})
    rel = pd.concat([rel[~rel["metric"].isin(sources)], pd.DataFrame(new_rows)], ignore_index=True)
    fp.reset_index().to_csv(src / "player_fingerprint.csv", index=False)
    rel.to_csv(src / "metric_reliability.csv", index=False)
    print(pd.DataFrame(new_rows).to_string(index=False))
    print(fp[new_cols].notna().sum().to_string())


if __name__ == "__main__":
    main()
