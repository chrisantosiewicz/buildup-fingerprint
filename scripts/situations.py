"""Numbers for the Explorer's Situations page, in five areas: under pressure, keeper and first phase,
through midfield, final third, and when we lose it.

Usage:
    python scripts/situations.py --data path/to/opendata/data --results outputs

Reads option_values.csv, decisions_style.parquet and turnovers.parquet from --results (run option_value.py and
fingerprint.py first) plus the raw events, and writes situations.json there. Every table carries its counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from buildup.io import FPS, load_all_events
from buildup.turnovers import possessions, turnover_mask

THIRD_CUTS = [-np.inf, -17.5, 17.5, np.inf]
THIRDS = ["own", "middle", "final"]
NON_OPEN_PLAY = ("set_play", "disruption")
BUILDUP = ("build_up", "create")
SHORT_M, LANE_M = 15, 2          # cue thresholds: pass length, and "a defender within 2 m of the lane"


def _third(x: pd.Series) -> pd.Series:
    return pd.cut(x, THIRD_CUTS, labels=THIRDS).astype(str)


def _press3(p: pd.Series) -> pd.Series:
    return pd.cut(p, [0, 2, 3, 5], labels=["none/low", "medium", "high"]).astype(str)


def _records(df: pd.DataFrame, nd: int = 4) -> list[dict]:
    df = df.reset_index()
    out = []
    for r in df.to_dict(orient="records"):
        out.append({k: (round(float(v), nd) if isinstance(v, (float, np.floating)) else
                        int(v) if isinstance(v, (np.integer, np.bool_)) else v) for k, v in r.items()})
    return out


def chain_outcomes(events: pd.DataFrame, turnovers: pd.DataFrame, window_s: float = 10.0) -> pd.DataFrame:
    """For every player possession: within the next `window_s` seconds of the same team's chain, did it
    progress a third (or shoot / reach the box), reach the middle third, shoot, lose the ball, concede a
    dangerous counter?"""
    pp = possessions(events)
    pp["lost"] = turnover_mask(pp)
    dz = turnovers[turnovers["danger_level"] >= 2]
    dang = set(zip(dz["match_id"], dz["loss_event_id"]))
    pp["dang_loss"] = [(m, e) in dang for m, e in zip(pp["match_id"], pp["event_id"])]
    keys = ["prog", "mid", "shot", "lost10", "dang10"]
    res = {k: np.zeros(len(pp), bool) for k in keys}
    for _, g in pp.groupby(["match_id", "period"]):
        ix, team, f0 = g.index.values, g["team_id"].values, g["frame_start"].values
        t0, t1, et = g["third_id_start"].values, g["third_id_end"].values, g["end_type"].values
        lost, dl = g["lost"].values, g["dang_loss"].values
        box = g["penalty_area_end"].fillna(False).values.astype(bool)
        for a in range(len(g)):
            for b in range(a, len(g)):
                if team[b] != team[a] or f0[b] > f0[a] + window_s * FPS:
                    break
                if t1[b] > t0[a] or t0[b] > t0[a] or et[b] == "shot" or box[b]:
                    res["prog"][ix[a]] = True
                if t1[b] >= 2 or t0[b] >= 2:
                    res["mid"][ix[a]] = True
                if et[b] == "shot":
                    res["shot"][ix[a]] = True
                if lost[b]:
                    res["lost10"][ix[a]] = True
                    res["dang10"][ix[a]] = bool(dl[b])
                    break
    for k in keys:
        pp[k] = res[k]
    return pp


def under_pressure(o: pd.DataFrame, d: pd.DataFrame, pp: pd.DataFrame) -> dict:
    out = {}
    # 1. what pressure changes: every option, by third x pressure x direction
    a = o.groupby(["third", "press", "dir"]).agg(
        options=("V", "size"), completion=("completion", "mean"), cost_mG=("V_cost", lambda s: s.mean() * 1000),
        value_mG=("V", lambda s: s.mean() * 1000))
    out["options"] = _records(a, 3)
    c = d[d["n_options"] >= 2]
    m = c.groupby("press")["margin"].agg(["median", "size"]).rename(columns={"median": "margin_mG", "size": "n"})
    m["margin_mG"] *= 1000
    out["margin"] = _records(m, 2)
    # 2. is going back a cop-out: chosen passes, share that were V's best, by third x pressure x direction
    b = d.groupby(["third", "press", "dir"]).agg(n=("picked_best", "size"), best=("picked_best", "mean"),
                                                vs_avg_mG=("bva", lambda s: s.mean() * 1000))
    out["direction_best"] = _records(b, 3)
    # 3. when to go through anyway: forward passes actually played under high pressure, by cue
    hp = d[d["passer_pressure_id"] >= 4]
    f = hp[hp["dir"] == "forward"]
    g = f.groupby(["third", "cue"]).agg(n=("cue", "size"), arrived=("arrived", "mean"),
                                        progress=("outcome_prog_10s", "mean"), counters=("outcome_conceded_danger", "sum"))
    out["cues"] = _records(g, 3)
    bk = hp[hp["dir"] == "back"].groupby("third").agg(n=("dir", "size"), progress=("outcome_prog_10s", "mean"))
    out["back_baseline"] = _records(bk, 3)
    # 4. do players read it: points above a random pick, and forward wanted vs played
    c = c.assign(chance=1 / c["n_options"])
    r = c.groupby(["third", "press4"]).agg(n=("picked_best", "size"), best=("picked_best", "mean"), chance=("chance", "mean"))
    r["lift_pts"] = (r["best"] - r["chance"]) * 100
    out["read"] = _records(r, 3)
    fw = c.groupby("press4").agg(n=("dir", "size"), best_forward=("best_dir", lambda s: (s == "forward").mean()),
                                 played_forward=("dir", lambda s: (s == "forward").mean()))
    out["forward_wanted"] = _records(fw, 3)
    # 5. carry or release under a high press (build-up and create)
    q = pp[(pp["overall_pressure_start_id"] >= 4) & pp["team_in_possession_phase_type"].isin(BUILDUP)
           & pp["end_type"].isin(["pass", "possession_loss"])].copy()
    q["carry"] = q["carry"].fillna(False).astype(bool).map({True: "carried", False: "released"})
    # split the loss: on the ball (dispossessed while carrying or holding) vs on the pass that followed
    q["lost_on_ball"] = q["lost"] & q["end_type"].eq("possession_loss")
    q["lost_on_pass"] = q["lost"] & q["end_type"].eq("pass")
    cr = q.groupby(["third", "carry"]).agg(n=("carry", "size"), lost=("lost", "mean"), lost_on_ball=("lost_on_ball", "mean"),
                                           lost_on_pass=("lost_on_pass", "mean"), losses=("lost", "sum"),
                                           chance_losses=("dang_loss", "sum"), progress=("prog", "mean"),
                                           counters=("dang10", "sum"))
    cr["chance_per_100"] = cr["chance_losses"] / cr["n"] * 100
    out["carry"] = _records(cr, 3)
    # how dangerous is each kind of loss (all pressure, build-up and create): a tackle vs a misplaced pass
    lz = pp[pp["lost"] & pp["team_in_possession_phase_type"].isin(BUILDUP) & pp["end_type"].isin(["pass", "possession_loss"])]
    lz = lz.assign(kind=lz["end_type"].map({"pass": "misplaced or cut-out pass", "possession_loss": "tackled on the ball"}))
    out["loss_kind_danger"] = _records(lz.groupby(["third", "kind"]).agg(n=("kind", "size"), chance=("dang_loss", "mean")), 3)
    return out


def keeper(pp: pd.DataFrame, turnovers: pd.DataFrame) -> dict:
    gk = pp[(pp["player_position"] == "GK") & (pp["end_type"] == "pass")].copy()
    length = np.hypot(gk["player_targeted_x_pass"] - gk["x_end"], gk["player_targeted_y_pass"] - gk["y_end"])
    gk["length"] = pd.cut(length.fillna(gk["pass_distance"]), [-1, 30, 45, 200],
                          labels=["short (under 30 m)", "medium (30-45 m)", "long (45 m+)"]).astype(str)
    gk["arrived"] = gk["pass_outcome"].eq("successful")
    gk["pressed"] = np.where(gk["overall_pressure_start_id"] >= 3, "pressed", "not pressed")
    agg = dict(n=("length", "size"), arrived=("arrived", "mean"), lost10=("lost10", "mean"),
               reached_middle=("mid", "mean"), counters=("dang10", "sum"))
    out = {"by_length": _records(gk.groupby("length").agg(**agg), 3),
           "by_length_pressed": _records(gk.groupby(["pressed", "length"]).agg(**agg), 3)}
    t = gk.groupby("team_shortname").agg(n=("length", "size"), short_share=("length", lambda s: s.str.startswith("short").mean()),
                                         lost10=("lost10", "mean"), reached_middle=("mid", "mean"))
    out["teams"] = _records(t, 3)
    out["teams_r_short_vs_lost10"] = round(float(t["short_share"].corr(t["lost10"])), 2)
    # first-phase losses: how the ball is lost in build-up and create, own vs middle third
    b = turnovers[turnovers["loss_phase_type"].isin(BUILDUP)].copy()
    b["third"] = b["loss_third"].map({"defensive_third": "own", "middle_third": "middle", "attacking_third": "final"})
    w = b.groupby(["third", "lost_by"]).agg(n=("turnover_id", "size"), chance=("dangerous_10s", "mean"),
                                            goals=("goal_15s", "sum"))
    out["first_phase_losses"] = _records(w[w["n"] >= 30], 3)
    pos = b.groupby("loss_player_position")["goal_15s"].sum()
    out["goals_after_buildup_loss"] = {"total": int(pos.sum()),
                                       "by_position": {k: int(v) for k, v in pos[pos > 0].sort_values(ascending=False).items()}}
    return out


def midfield(d: pd.DataFrame, pp: pd.DataFrame) -> dict:
    out = {}
    # no option ahead at the start of a build-up / create possession: what holding the ball buys
    n = pp[pp["team_in_possession_phase_type"].isin(BUILDUP) & (pp["n_passing_options_ahead_at_start"] == 0)
           & pp["end_type"].isin(["pass", "possession_loss"])].copy()
    n["hold"] = pd.cut(n["duration"], [-1, 1, 2, 3, 99], labels=["under 1 s", "1-2 s", "2-3 s", "3 s or more"]).astype(str)
    n["appeared"] = n["n_passing_options_ahead_at_end"].fillna(0) > 0
    n["forward"] = n["pass_direction"].eq("forward") if "pass_direction" in n else False
    out["no_option"] = _records(n.groupby("hold").agg(n=("hold", "size"), option_appeared=("appeared", "mean"),
                                                      lost=("lost", "mean")), 3)
    # the routine ball that gets cut out: build-up / create passes by direction and pressure
    p = d[d["phase"].isin(BUILDUP)].copy()
    p["press2"] = np.where(p["passer_pressure_id"] >= 4, "high", "low / medium")
    g = p.groupby(["dir", "press2"]).agg(n=("dir", "size"), lost=("poss_lost", "mean"),
                                         losses=("poss_lost", "sum"), chances=("outcome_conceded_danger", "sum"))
    g["chance_if_lost"] = g["chances"] / g["losses"].replace(0, np.nan)
    out["routine_ball"] = _records(g, 4)
    return out


def final_third(o: pd.DataFrame, d: pd.DataFrame) -> dict:
    out = {}
    f = d[d["third"] == "final"].copy()
    kind = np.select([f["chosen_cut"], f["chosen_box"], f["pass_dx"] < -2],
                     ["cut-back into the box", "forward into the box", "recycle back"], "other pass")
    f["kind"] = kind
    out["kinds"] = _records(f.groupby("kind").agg(n=("kind", "size"), arrived=("arrived", "mean"),
                                                  shot10=("shot10", "mean")), 3)
    x = f[f["box_comp"].notna()].copy()
    x["band"] = pd.cut(x["box_comp"], [0, .4, .6, .8, 1], labels=["under 40%", "40-60%", "60-80%", "80%+"]).astype(str)
    x["took"] = np.where(x["chosen_box"], "played into the box", "kept it outside")
    out["box_option"] = _records(x.groupby(["band", "took"]).agg(n=("took", "size"), shot10=("shot10", "mean"),
                                                                 lost=("poss_lost", "mean")), 3)
    c = f[f["n_options"] >= 2]
    out["picked_best_shot"] = {"n": int(len(c)),
                               "picked": round(float(c.loc[c["picked_best"], "shot10"].mean()), 3),
                               "not_picked": round(float(c.loc[~c["picked_best"], "shot10"].mean()), 3)}
    return out


def losing_it(turnovers: pd.DataFrame, d: pd.DataFrame) -> dict:
    t = turnovers.copy()
    out = {"by_phase": _records(t.groupby("loss_phase_type").agg(n=("turnover_id", "size"), chance=("dangerous_10s", "mean"),
                                                                goals=("goal_15s", "sum")), 3)}
    bu = t["loss_phase_type"].isin(BUILDUP)
    out["buildup_share"] = {"turnovers": round(float(bu.mean()), 3),
                            "chances": round(float(t.loc[bu, "dangerous_10s"].sum() / t["dangerous_10s"].sum()), 3),
                            "goals": round(float(t.loc[bu, "goal_15s"].sum() / max(t["goal_15s"].sum(), 1)), 3)}
    # failed build-up passes: was a better option available?
    fp = d[d["phase"].isin(BUILDUP) & d["poss_lost"]].copy()
    fp["type"] = np.where(fp["picked_best"], "played V's best option", "a better option was available")
    out["failed_passes"] = _records(fp.groupby("type").agg(n=("type", "size"), completion=("completion", "mean"),
                                                           chance=("outcome_conceded_danger", "mean")), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="outputs")
    args = ap.parse_args()
    R = Path(args.results)
    events = load_all_events(args.data)
    turnovers = pd.read_parquet(R / "turnovers.parquet")
    pp = chain_outcomes(events, turnovers)
    pp = pp[~pp["team_in_possession_phase_type"].isin(NON_OPEN_PLAY)].copy()
    pp["third"] = pp["third_start"].map({"defensive_third": "own", "middle_third": "middle", "attacking_third": "final"})

    o = pd.read_csv(R / "option_values.csv", low_memory=False)
    d = pd.read_parquet(R / "decisions_style.parquet")
    d = d[d["outcome_prog_10s"].notna()].copy()
    o = o[o["decision_id"].isin(set(d["decision_id"]))].copy()
    for df in (o, d):
        df["third"] = _third(df["passer_x"])
        df["press"] = _press3(df["passer_pressure_id"])
        df["dir"] = np.select([df["pass_dx"] > 2, df["pass_dx"] < -2], ["forward", "back"], "sideways")
    d["press4"] = d["passer_pressure_id"].clip(upper=4).map({1: "none", 2: "low", 3: "medium", 4: "high"})
    d["picked_best"] = d["picked_best"].astype(bool)
    d["poss_lost"] = d["poss_lost"].astype(bool)
    d["outcome_prog_10s"] = d["outcome_prog_10s"].astype(float)
    d["outcome_conceded_danger"] = d["outcome_conceded_danger"].astype(float)
    d["arrived"] = d["poss_pass_outcome"].eq("successful")
    short, clean = d["pass_len"] <= SHORT_M, d["trk_lane_n2m"] == 0
    d["cue"] = np.select([short & clean, short | clean], ["short and clean", "short or clean"], "long or crowded")
    srt = o.sort_values(["decision_id", "V"], ascending=[True, False])
    top = srt.groupby("decision_id").agg(best_dx=("pass_dx", "first"),
                                         margin=("V", lambda s: s.iloc[0] - s.iloc[1] if len(s) > 1 else np.nan))
    d = d.join(top, on="decision_id")
    d["best_dir"] = np.select([d["best_dx"] > 2, d["best_dx"] < -2], ["forward", "back"], "sideways")
    o["box"] = (o["opt_x"] > 36) & (o["opt_y"].abs() < 20.16)
    ch = o[o["chosen"]].set_index("decision_id")
    d["chosen_box"] = d["decision_id"].map(ch["box"]).fillna(False).astype(bool)
    d["chosen_cut"] = d["chosen_box"] & (d["pass_dx"] < 0)
    d["box_comp"] = d["decision_id"].map(o[o["box"]].groupby("decision_id")["completion"].max())
    d = d.join(pp.set_index(["match_id", "event_id"])[["shot"]].rename(columns={"shot": "shot10"}),
               on=["match_id", "poss_event_id"])
    d["shot10"] = d["shot10"].fillna(False).astype(float)

    out = {"notes": {"window_s": 10, "short_m": SHORT_M, "lane_m": LANE_M,
                     "thirds": "own < -17.5 m < middle < 17.5 m < final (passer's x, attacking +x)"},
           "pressure": under_pressure(o, d, pp), "keeper": keeper(pp, turnovers),
           "midfield": midfield(d, pp), "final_third": final_third(o, d), "losing": losing_it(turnovers, d)}
    (R / "situations.json").write_text(json.dumps(out, indent=1))
    print("wrote", R / "situations.json")


if __name__ == "__main__":
    main()
