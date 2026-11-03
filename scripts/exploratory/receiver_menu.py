"""Receiver's menu and build-up tempo, with the odd/even reliability check.

Receiver's menu: for each completed pass, the receiver's own next passing decision (same team, next
player possession, same player) and every option they had then, already valued by the model.
  menu_best    best option value the receiver had (what the pass set up, realised rather than predicted)
  menu_mean    average option value on their menu
  menu_n       number of options
  took_best    receiver picked their best option
Build-up tempo: time on the ball in build_up/create possessions, split by pressure at the start.
"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from buildup.fingerprint import split_half

o = pd.read_csv("out11/option_values.csv", low_memory=False,
                usecols=["decision_id", "match_id", "poss_event_id", "player_id", "chosen", "received", "V", "P", "completion"])
d = pd.read_parquet("out11/decisions_style.parquet")
p = pd.read_parquet("out11/possessions_style.parquet")
mr = {m: i for i, m in enumerate(sorted(d.match_id.unique()))}
R = {}

# --- link passes to the receiver's next decision
pp = p.sort_values(["match_id", "frame_start"])[["match_id", "event_id", "player_id", "team_id", "end_type", "duration",
                                                 "overall_pressure_start_id", "team_in_possession_phase_type"]].copy()
for c in ["event_id", "player_id", "team_id", "end_type", "duration", "overall_pressure_start_id", "match_id"]:
    pp["next_" + c] = pp[c].shift(-1)
pp = pp[pp.next_match_id == pp.match_id]
menu = o.groupby("decision_id").agg(menu_best=("V", "max"), menu_mean=("V", "mean"), menu_n=("V", "size"),
                                    poss_event_id=("poss_event_id", "first"), match_id=("match_id", "first"))
ch = o[o.chosen == True][["decision_id", "V"]].rename(columns={"V": "menu_chosen"})  # noqa: E712
menu = menu.merge(ch, left_on="decision_id", right_on="decision_id")
menu["took_best"] = (menu.menu_chosen >= menu.menu_best - 1e-12).astype(float)

c = d[d.poss_pass_outcome.eq("successful")].merge(
    pp[["match_id", "event_id", "next_event_id", "next_player_id", "next_end_type", "next_duration", "next_overall_pressure_start_id"]],
    left_on=["match_id", "poss_event_id"], right_on=["match_id", "event_id"], how="left")
c = c[c.next_player_id == c.player_id]
c = c.merge(menu.drop(columns="decision_id").add_prefix("r_"), left_on=["match_id", "next_event_id"],
            right_on=["r_match_id", "r_poss_event_id"], how="left")
R["linked"] = {"completed_passes": int(d.poss_pass_outcome.eq("successful").sum()), "receiver_possession_found": int(len(c)),
               "receiver_made_a_pass_decision": int(c.r_menu_best.notna().sum()),
               "receiver_ended_otherwise": c[c.r_menu_best.isna()].next_end_type.value_counts().to_dict()}
cc = c[c.r_menu_best.notna()].copy()
R["predicted_P_vs_realised_menu_best_r"] = round(float(cc.P.corr(cc.r_menu_best)), 3)
R["menu_summary"] = {"options_mean": round(float(cc.r_menu_n.mean()), 2), "receiver_took_best": round(float(cc.r_took_best.mean()), 3),
                     "menu_best_mean_mG": round(float(cc.r_menu_best.mean() * 1000), 2)}

def rel(df, col, by="player", mh=15, within="pos_group"):
    r = split_half(df[df[col].notna()], col, by, mr, mh, within=within)
    t = split_half(df[df[col].notna()], col, "team_shortname", mr, 1, within=None)
    return {**r, "team_r": t["split_half_r"]}

R["reliability"] = {
    "passer_menu_best (realised provider)": rel(cc, "r_menu_best"),
    "passer_menu_mean": rel(cc, "r_menu_mean"),
    "passer_menu_n": rel(cc, "r_menu_n"),
    "passer_predicted_provider_same_passes": rel(cc, "provided"),
}
# receiver side: as receiver, how often they took their best option, and their gap
rv = cc.assign(player=cc.player_targeted_name if "player_targeted_name" in cc else cc.player_name)
rv["recv_gap"] = rv.r_menu_chosen - rv.r_menu_best
rpos = d.groupby("player").pos_group.agg(lambda s: s.mode().iloc[0])
rv["player"] = rv["player_name"]; rv["pos_group"] = rv.player.map(rpos)
R["reliability"]["receiver_took_best"] = rel(rv[rv.pos_group.notna()], "r_took_best")
R["reliability"]["receiver_gap_to_best"] = rel(rv[rv.pos_group.notna()], "recv_gap")

# --- build-up tempo, split by pressure at the start of the possession
b = p[p.team_in_possession_phase_type.isin(["build_up", "create"])].copy()
b["press"] = np.select([b.overall_pressure_start_id >= 4, b.overall_pressure_start_id <= 2], ["high", "low"], "medium")
b["first_time"] = (b.duration <= 0.5).astype(float)
R["buildup_tempo"] = {
    "possessions": int(len(b)),
    "median_s_by_pressure": b.groupby("press").duration.median().round(2).to_dict(),
    "mean_s_by_pressure": b.groupby("press").duration.mean().round(2).to_dict(),
    "reliability": {
        "time_on_ball_buildup": rel(b, "duration"),
        "time_on_ball_buildup_high_pressure": rel(b[b.press == "high"], "duration", mh=8),
        "time_on_ball_buildup_low_pressure": rel(b[b.press == "low"], "duration", mh=8),
        "first_time_share_buildup": rel(b, "first_time"),
        "first_time_share_high_pressure": rel(b[b.press == "high"], "first_time", mh=8),
    }}
cc.to_parquet("out11/receiver_menu.parquet")
json.dump(R, open("out11/receiver_menu.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
