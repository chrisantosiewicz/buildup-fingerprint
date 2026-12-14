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
    _extra(root, rng, fp, o)
    lost = ch[~ch["received"]].copy()
    lost["danger"] = lost["cost"] > lost["cost"].quantile(0.8)
    lost.groupby("team_shortname").agg(bu_turnovers=("decision_id", "size"), danger=("danger", "sum")).rename_axis(
        "losing_team").reset_index().assign(goals=0).to_csv(root / "team_buildup_turnovers.csv", index=False)
    return root


ROLES = {"GK": (-45, 0), "LCB": (-30, 10), "RCB": (-30, -10), "LB": (-18, 26), "RB": (-18, -26), "DM": (-15, 0),
         "LM": (-2, 10), "RM": (-2, -10), "LW": (10, 22), "RW": (10, -22), "CF": (14, 0)}


def _extra(root: Path, rng, fp: pd.DataFrame, o: pd.DataFrame) -> None:
    """The Situations and Team styles files, synthetic, in the shape scripts/situations.py, team_maps.py,
    team_traits.py and decision_frames.py write them."""
    (root / "situations.json").write_text((Path(__file__).with_name("situations_demo.json")).read_text())
    matches = sorted(o["match_id"].unique())
    pd.DataFrame({"match_id": matches, "label": [f"{TEAMS[m % 3]} {m % 3}-{m % 2} {TEAMS[(m + 1) % 3]}, {m} Nov"
                                                 for m in matches]}).to_csv(root / "matches.csv", index=False)
    shape = []
    for t in TEAMS:
        squad = fp[fp["team"] == t].index.tolist()
        for state, dx in [("in possession", 6), ("out of possession", -6)]:
            for (role, (x, y)), p in zip(ROLES.items(), squad):
                shape.append({"team": t, "state": state, "player_id": hash(p) % 10**6, "short_name": p, "number": 1,
                              "role": role, "frames": int(rng.integers(500, 3000)), "matches": 3,
                              "x": x + dx + rng.normal(0, 2), "y": y + rng.normal(0, 2), "share": 1.0})
    pd.DataFrame(shape).to_csv(root / "team_shape.csv", index=False)
    ch = o[o["chosen"]]
    lost = ch[~ch["received"]]
    losses = pd.DataFrame({
        "match_id": lost["match_id"].values, "losing_team": lost["team_shortname"].values,
        "loss_x": lost["opt_x"].values, "loss_y": lost["opt_y"].values,
        "lost_by": rng.choice(["failed_pass", "dispossessed", "lost_at_reception"], len(lost)),
        "loss_phase_type": "build_up", "loss_player_name": lost["player_in_possession_name"].values,
        "loss_pressure_id": lost["passer_pressure_id"].values, "dangerous_10s": rng.random(len(lost)) < 0.1,
        "regaining_team": [TEAMS[(TEAMS.index(t) + 1) % 3] for t in lost["team_shortname"]],
        "regain_x": -lost["opt_x"].values, "regain_y": -lost["opt_y"].values,
        "regain_type": rng.choice(["pass_interception", "recovery"], len(lost)), "regain_player_name": "Demo player"})
    losses.to_csv(root / "team_losses.csv", index=False)
    xe, ye = np.linspace(-52.5, 52.5, 7), np.linspace(-34, 34, 5)
    zones = []
    for t in TEAMS:
        for zx in range(6):
            for zy in range(4):
                r = {"team": t, "zx": zx, "zy": zy, "x0": xe[zx], "x1": xe[zx + 1], "y0": ye[zy], "y1": ye[zy + 1],
                     "matches": 3}
                for col, lam in [("losses", 3), ("chance_losses", 0.3), ("passes", 40), ("pressed", 8),
                                 ("opp_passes", 40), ("opp_pressed", 8), ("regains", 3), ("regain_chances", 0.3)]:
                    r[col] = float(rng.poisson(lam))
                    r[f"{col}_pm"], r[f"{col}_league"] = r[col] / 3, lam / 3
                r["value_mG"] = r["passes"] * rng.normal(2, 1)
                r["value_mG_pm"], r["value_mG_league"] = r["value_mG"] / 3, 40 * 2 / 3
                zones.append(r)
    pd.DataFrame(zones).to_csv(root / "team_zones.csv", index=False)
    card = {}
    for i, t in enumerate(TEAMS):
        m = {k: {"value": v, "rank": i + 1, "of": 3, "league": v, "high_is": "neutral"} for k, v in
             [("buildup_losses_pm", 18.0 + i), ("own_third_losses_pm", 5.0 + i), ("chances_after_buildup_loss_pm", 1.5),
              ("keeper_short", 0.6), ("keeper_lost10", 0.35), ("back_under_pressure", 0.3)]}
        card[t] = {"matches": 3, "metrics": m, "buildup_losses": 50,
                   "who": [{"loss_player_name": fp[fp["team"] == t].index[0], "loss_player_position": "CB",
                            "losses": 7, "pressed": 3, "chances": 1, "dispossessed": 2}],
                   "how": [{"lost_by": "failed_pass", "n": 30, "chances": 2}, {"lost_by": "dispossessed", "n": 20, "chances": 3}]}
    (root / "team_card.json").write_text(json.dumps(card))
    drv = []
    for t in TEAMS:
        for trait, label, kind in [("long_share", "Long passes (>30 m)", "share"), ("forwardness", "Forwardness", "mean")]:
            for p in fp[fp["team"] == t].index:
                rate = float(rng.uniform(0, 0.3)) if kind == "share" else float(rng.normal(0, 1))
                drv.append({"team_shortname": t, "player": p, "position": fp.at[p, "pos_group"], "n": 40, "rate": rate,
                            "count": rate * 40, "team_rate": 0.1, "team_n": 480, "share_events": 1 / 12,
                            "share_count": 1 / 12 if kind == "share" else np.nan, "pull": (rate - 0.1) / 12,
                            "league_rate": 0.1, "trait": trait, "label": label, "kind": kind})
    pd.DataFrame(drv).to_csv(root / "team_drivers.csv", index=False)
    fr = []
    for did, g in ch.groupby("decision_id"):
        px, py = g["passer_x"].iat[0], g["passer_y"].iat[0]
        for k in range(22):
            fr.append({"decision_id": did, "player_id": k, "x": px + rng.normal(0, 15), "y": py + rng.normal(0, 12),
                       "detected": bool(rng.random() < 0.8), "short_name": f"P{k}", "number": k, "role": "",
                       "side": "attacking" if k < 11 else "defending"})
    pd.DataFrame(fr).to_parquet(root / "decision_frames.parquet", index=False)
