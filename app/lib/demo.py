"""Synthetic demo data: the pipeline's output files, made up, so the app runs without the 2 GB download.

Everything here is invented: three fictional teams, made-up players and decisions laid out so the pitch views
look like football (forward options are riskier and worth more, back passes are safe and cheap). The folder gets
a DEMO.txt marker and the app shows a banner while it is open. No result from this data means anything.

    python -m buildup demo            # writes demo data and opens the app
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TEAMS = ["Harbour City (demo)", "Riverside United (demo)", "Northgate FC (demo)"]
POS = ["CB", "FB", "MF", "AM"]
STYLE = ["long_share", "forwardness", "risk", "back_under_pressure", "carry_share", "quick_release", "tempo",
         "tempo_buildup", "run_behind_share", "run_short_share", "run_wide_share"]
QUALITY = ["provider", "decision_quality", "creator"]
# Real reliabilities from metric_reliability.csv, so the claim rules behave as they do on real data.
REL = {"long_share": 0.68, "forwardness": 0.43, "risk": 0.33, "back_under_pressure": 0.59, "carry_share": 0.49,
       "quick_release": 0.42, "tempo": 0.53, "tempo_buildup": 0.41, "run_behind_share": 0.52,
       "run_short_share": 0.56, "run_wide_share": 0.52, "provider": 0.55, "decision_quality": 0.32, "creator": 0.42}
LABELS = {"long_share": "Long passes (>30 m)", "forwardness": "Forwardness (vs average option)",
          "risk": "Risk accepted (vs average option)", "back_under_pressure": "Back passes under high pressure",
          "carry_share": "Carries", "quick_release": "Quick release (<=1 s)", "tempo": "Time on the ball (s)",
          "tempo_buildup": "Time on the ball in build-up (s)", "run_behind_share": "Runs in behind",
          "run_short_share": "Runs coming short", "run_wide_share": "Runs wide", "provider": "Provider",
          "decision_quality": "Decision quality", "creator": "Creator"}
FIRST = "ABCDEFGHJKLMNPRSTW"
LAST = ["Archer", "Bell", "Costa", "Doyle", "Evans", "Fox", "Grant", "Hale", "Ito", "Jensen", "Kane", "Lowe"]


def _players(rng) -> pd.DataFrame:
    names = [f"{FIRST[(t * 5 + i) % len(FIRST)]}. {LAST[i]}{'' if t == 0 else ' ' + 'II III'.split()[t - 1]}"
             for t in range(len(TEAMS)) for i in range(12)]
    fp = pd.DataFrame({"team": [TEAMS[i // 12] for i in range(len(names))],
                       "pos_group": [POS[i % 4] for i in range(len(names))],
                       "n_decisions": rng.integers(40, 250, len(names)),
                       "n_possessions": rng.integers(50, 280, len(names))}, index=pd.Index(names, name="player"))
    for m in STYLE + QUALITY:
        fp[m] = rng.normal(0, 1, len(fp))
        fp[m + "_pct"] = fp.groupby("pos_group")[m].rank(pct=True)
        fp[m + "_p_above"] = fp[m + "_pct"]
        fp[m + "_tier"] = np.where(fp[m + "_pct"] > 0.8, "above average",
                                   np.where(fp[m + "_pct"] < 0.2, "below average", "around average"))
    return fp


def _options(rng, fp: pd.DataFrame, matches: int = 8, per_match: int = 150) -> pd.DataFrame:
    rows, did = [], 0
    players = fp.index.tolist()
    for match in range(1, matches + 1):
        for k in range(per_match):
            passer = players[rng.integers(len(players))]
            team = fp.at[passer, "team"]
            mates = [p for p in players if fp.at[p, "team"] == team and p != passer]
            px, py = rng.uniform(-45, 15), rng.uniform(-28, 28)
            pressure = int(rng.integers(1, 6))
            n_opt = int(rng.integers(2, 5))
            picks = rng.choice(len(mates), n_opt, replace=False)
            minute, second = int(k * 0.6), int(rng.integers(60))
            values = []
            for j, m in enumerate(picks):
                dx = [-14, 6, 18, 30][j % 4] + rng.normal(0, 4)      # back, square, forward, long forward
                ox, oy = float(np.clip(px + dx, -50, 50)), float(np.clip(py + rng.normal(0, 14), -32, 32))
                forward = max(dx, 0) / 30
                comp = float(np.clip(0.97 - 0.35 * forward - 0.04 * pressure + rng.normal(0, 0.03), 0.4, 0.99))
                threat = 0.002 + 0.012 * ((ox + 52) / 105) ** 3
                prog = max(0.0, 0.004 + 0.010 * forward + rng.normal(0, 0.003))
                cost = 0.004 + 0.02 * max(0.0, (10 - ox) / 60)          # lost deeper = costlier
                vr, vp, vc = comp * threat, comp * prog, (1 - comp) * cost
                values.append(vr + vp - vc)
                rows.append(dict(decision_id=did, match_id=match, period=1 + (k >= per_match // 2),
                                 minute_start=minute, second_start=second, player_name=mates[m],
                                 player_in_possession_name=passer, team_shortname=team, opt_x=ox, opt_y=oy,
                                 passer_x=px, passer_y=py, xpass_completion=comp, completion=comp, xthreat=threat,
                                 P=prog, cost=cost, V=vr + vp - vc, V_reward=vr, V_progression=vp, V_cost=vc,
                                 chosen=False, received=False, phase="build_up", passer_pressure_id=pressure,
                                 pitch_length=105, pitch_width=68))
            # Players pick the best option a little over half the time, otherwise something close.
            order = np.argsort(values)[::-1]
            pick = order[0] if rng.random() < 0.55 else order[min(1 + rng.integers(2), n_opt - 1)]
            row = rows[len(rows) - n_opt + pick]
            row["chosen"], row["received"] = True, bool(rng.random() < row["completion"])
            did += 1
    o = pd.DataFrame(rows)
    o["is_best"] = o["V"] == o.groupby("decision_id")["V"].transform("max")
    return o


def write(root: str | Path, seed: int = 0, options: bool = True) -> Path:
    root = Path(root)
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "DEMO.txt").write_text("Synthetic demo data written by buildup.demo. Nothing here is real.\n")
    fp = _players(rng)
    fp.to_csv(root / "player_fingerprint.csv")
    pd.DataFrame([{"metric": m, "label": LABELS[m], "kind": "style" if m in STYLE else "quality",
                   "player_r_raw": r, "player_r_within_position": r / 2, "player_reliability": r, "players": 40,
                   "team_r": 0.5} for m, r in REL.items()]).to_csv(root / "metric_reliability.csv", index=False)
    ts = pd.DataFrame({c: rng.normal(0, 1, len(TEAMS)) for c in ["directness", "risk_axis", "long_share",
                                                                "forwardness", "carry_share", "creator"]},
                      index=pd.Index(TEAMS, name="team_shortname"))
    ts["provider"], ts["progress_10s"] = rng.uniform(0.005, 0.009, len(TEAMS)), rng.uniform(0.34, 0.43, len(TEAMS))
    ts["conceded_danger"], ts["decision_quality"], ts["picked_best"] = rng.uniform(0.002, 0.01, len(TEAMS)), 0.0, 0.55
    ts.to_csv(root / "team_style.csv")
    pd.DataFrame({"team_shortname": TEAMS, "picked_best": 0.55, "progress_10s": ts["progress_10s"].values,
                  "conceded_danger": ts["conceded_danger"].values, "back_pass_best_share_under_high_pressure": 0.6,
                  "creator_share": 0.05}).to_csv(root / "team_buildup.csv", index=False)
    (root / "buildup_results.json").write_text(json.dumps({
        "n_decisions": 1200, "share_picked_best_option": 0.55,
        "completion_model": {"auc": {"skillcorner_xpass": 0.9, "with_tracking": 0.95}},
        "validation": {"progress_10s_auc": {"V": 0.65}, "progress_rate_by_V_quintile": {"0": 0.25, "4": 0.6}},
        "share_picked_best_by_pressure": {"1.0": 0.56, "4.0": 0.59},
        "direction_by_pressure": {"share_best": {"high": {"backward": 0.55, "forward": 0.6, "sideways": 0.5}},
                                  "bva": {"high": {"backward": 0.0005, "forward": 0.003, "sideways": 0.003}}},
        "gamma_sensitivity": [{"gamma": 1, "share_picked_best": 0.55}]}))
    o = _options(rng, fp)
    if options:
        o.to_csv(root / "option_values.csv", index=False)
    ch = o[o["chosen"]].copy()
    ch["gap"] = ch["V"] - o.groupby("decision_id")["V"].max().reindex(ch["decision_id"]).to_numpy()
    worst = ch.nsmallest(12, "gap")
    clips = pd.DataFrame({"kind": "missed_option", "match_id": worst["match_id"], "period": worst["period"],
                          "clock": worst["minute_start"].astype(str) + ":" + worst["second_start"].astype(str).str.zfill(2),
                          "team": worst["team_shortname"], "player": worst["player_in_possession_name"],
                          "what": "passed to " + worst["player_name"] + " instead of a better option",
                          "value_mG": (worst["gap"] * 1000).round(2)})
    clips.to_csv(root / "clips.csv", index=False)
    pd.DataFrame({"player": fp.index[:3], "team": TEAMS[0], "n": [40, 25, 33], "median_s": [1.4, 2.2, 1.8],
                  "quick_recycle": [0.55, 0.3, 0.42], "lost": [0.05, 0.08, 0.0], "made_option": [0.4, 0.3, 0.5],
                  "pos": "CB"}).to_csv(root / "no_option_players.csv", index=False)
    lost = ch[~ch["received"]].copy()
    lost["danger"] = lost["cost"] > lost["cost"].quantile(0.8)
    lost.groupby("team_shortname").agg(bu_turnovers=("decision_id", "size"), danger=("danger", "sum")).rename_axis(
        "losing_team").reset_index().assign(goals=0).to_csv(root / "team_buildup_turnovers.csv", index=False)
    return root
