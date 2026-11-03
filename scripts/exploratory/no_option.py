"""When the receiver has no option ahead: how fast do they recycle, and does it cost them?"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from buildup.fingerprint import split_half
p = pd.read_parquet("out11/possessions_style.parquet")
mr = {m: i for i, m in enumerate(sorted(p.match_id.unique()))}
b = p[p.team_in_possession_phase_type.isin(["build_up", "create"]) & p.n_passing_options_ahead_at_start.notna()].copy()
b["no_option"] = b.n_passing_options_ahead_at_start.eq(0)
b["recycle"] = (b.end_type.eq("pass") & b.pass_direction.isin(["backward", "sideway_left", "sideway_right"])).astype(float)
b["forward_pass"] = (b.end_type.eq("pass") & b.pass_direction.eq("forward")).astype(float)
b["lost"] = b.end_type.eq("possession_loss").astype(float)
b["made_option"] = (b.opt_ahead_gain > 0).astype(float)
b["quick_recycle"] = ((b.recycle == 1) & (b.duration <= 1.5)).astype(float)
R = {"possessions": int(len(b)), "no_option_share": round(float(b.no_option.mean()), 3)}
g = b.groupby("no_option").agg(n=("duration", "size"), median_s=("duration", "median"), recycle=("recycle", "mean"),
                               forward=("forward_pass", "mean"), lost=("lost", "mean"), made_option=("made_option", "mean"))
R["no_option_vs_option"] = g.round(3).reset_index().to_dict("records")
n = b[b.no_option].copy()
# does holding longer pay off when there's no option?
n["hold"] = pd.cut(n.duration, [-1, 1, 2, 3, np.inf], labels=["<1s", "1-2s", "2-3s", "3s+"])
R["no_option_by_hold_time"] = n.groupby("hold").agg(n=("lost", "size"), lost=("lost", "mean"), recycle=("recycle", "mean"),
                                                   forward=("forward_pass", "mean"), made_option=("made_option", "mean"),
                                                   epv_gain=("epv_gain", "mean")).round(4).reset_index().astype({"hold": str}).to_dict("records")
def rel(df, col, mh=8):
    r = split_half(df[df[col].notna()], col, "player", mr, mh)
    t = split_half(df[df[col].notna()], col, "team_shortname", mr, 1, within=None)
    return {**r, "team_r": t["split_half_r"]}
R["reliability_no_option"] = {c: rel(n, c) for c in ["duration", "quick_recycle", "recycle", "lost", "made_option"]}
R["reliability_no_option_mh12"] = {c: rel(n, c, 12) for c in ["duration", "quick_recycle"]}
# relative to their own tempo when they have options: extra seconds held with no option
w = b.groupby(["player", "no_option"]).duration.mean().unstack()
R["players_with_both"] = int(w.dropna().shape[0])
# player table: no-option profile
pos = p.groupby("player").pos_group.agg(lambda s: s.mode().iloc[0])
t = n.groupby("player").agg(team=("team_shortname", "first"), n=("duration", "size"), median_s=("duration", "median"),
                            quick_recycle=("quick_recycle", "mean"), lost=("lost", "mean"), made_option=("made_option", "mean"))
t["pos"] = t.index.map(pos)
t = t[t.n >= 30].sort_values("median_s")
t.to_csv("out11/no_option_players.csv")
R["players_30plus"] = int(len(t))
R["team"] = n.groupby("team_shortname").agg(median_s=("duration", "median"), quick_recycle=("quick_recycle", "mean"),
                                           lost=("lost", "mean"), made_option=("made_option", "mean")).round(3).sort_values("median_s").reset_index().to_dict("records")
json.dump(R, open("out11/no_option.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "team"}, indent=1, default=str))
print(pd.DataFrame(R["team"]).to_string())
print(t.groupby("pos").head(3).to_string())
