"""Leak check for the tracking space features used by the completion model.

For every chosen pass, measure how close the nearest defender is to the intended receiver at
several moments around the pass, and ask how well that one number separates completed from failed
passes (AUC). If the signal reflects the situation the passer saw, it is already strong before the
pass and rises gradually. If it were leaking the interception, it would be weak before the pass and
jump at or after it. The model's features are taken 0.3 s before the pass (FRAME_OFFSET in space.py).

    python scripts/space_leak_check.py --data <opendata/data> --out outputs
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from buildup.io import FPS, load_all_events
from buildup.options import option_table
from buildup.space import FRAME_OFFSET
from buildup.tracking import MatchTracking

# Offsets from the logged pass frame, in frames (10 fps): 2 s before to 1 s after.
LAGS = [-20, -10, -5, FRAME_OFFSET, 0, 5, 10]
N_BOOT = 1000


def nearest_defender(args) -> pd.DataFrame:
    """Nearest-opponent distance to the intended receiver at each lag, for one match."""
    data_dir, match_id, passes = args
    mt = MatchTracking(data_dir, match_id)
    rows = []
    for r in passes.itertuples():
        row = {"decision_id": r.decision_id}
        for lag in LAGS:
            s = mt.snapshot(int(r.pass_frame) + lag, int(r.team_id), int(r.period))
            if s is None or r.player_id not in set(s["player_id"]):
                row[lag] = np.nan
                continue
            s = s.set_index("player_id")
            opp = s[s["team"] == "opp"]
            rx, ry = s.at[r.player_id, "x_rel"], s.at[r.player_id, "y_rel"]
            row[lag] = float(np.hypot(opp["x_rel"] - rx, opp["y_rel"] - ry).min()) if len(opp) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def auc_by_lag(m: pd.DataFrame) -> dict:
    y = m["completed"].to_numpy()
    out = {}
    for lag in LAGS:
        v = m[lag].notna().to_numpy()
        out[lag] = float(roc_auc_score(y[v], m.loc[v, lag])) if len(np.unique(y[v])) == 2 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    opts = option_table(load_all_events(args.data))
    ch = opts[opts["chosen"] & opts["xpass_completion"].notna()].copy()
    ch["completed"] = (ch["received"] == True).astype(int)  # noqa: E712
    cols = ["decision_id", "pass_frame", "period", "team_id", "player_id"]
    jobs = [(args.data, mid, g[cols]) for mid, g in ch.groupby("match_id")]
    with ProcessPoolExecutor(args.workers) as ex:
        d = pd.concat(list(ex.map(nearest_defender, jobs)), ignore_index=True)
    m = ch[["decision_id", "match_id", "completed", "xpass_completion"]].merge(d, on="decision_id")

    point = auc_by_lag(m)
    # Match bootstrap: resample whole matches so the intervals respect within-match correlation.
    rng = np.random.default_rng(0)
    matches = m["match_id"].unique()
    by_match = {k: g for k, g in m.groupby("match_id")}
    boots = []
    for _ in range(N_BOOT):
        b = pd.concat([by_match[k] for k in rng.choice(matches, len(matches))], ignore_index=True)
        boots.append(auc_by_lag(b))
    boots = pd.DataFrame(boots)

    res = {
        "n_passes": int(len(m)), "n_matches": int(len(matches)),
        "completion_rate": round(float(m["completed"].mean()), 3),
        "skillcorner_xpass_auc": round(float(roc_auc_score(m["completed"], m["xpass_completion"])), 3),
        "model_feature_offset_s": FRAME_OFFSET / FPS,
        "nearest_defender_auc": {
            f"{lag / FPS:+.1f} s": {
                "auc": round(point[lag], 3),
                "ci95": [round(float(boots[lag].quantile(0.025)), 3), round(float(boots[lag].quantile(0.975)), 3)],
                "n": int(m[lag].notna().sum()),
            } for lag in LAGS
        },
    }
    (out / "space_leak_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
