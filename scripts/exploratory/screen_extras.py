"""Screen extra style measures with the odd/even check (player within position, team)."""
import pandas as pd, numpy as np, json, glob, warnings; warnings.filterwarnings("ignore")
from buildup.fingerprint import split_half
d = pd.read_parquet("out11/decisions_style.parquet")
p = pd.read_parquet("out11/possessions_style.parquet")
mr = {m: i for i, m in enumerate(sorted(d.match_id.unique()))}
pos = p.groupby("player_id").pos_group.agg(lambda s: s.mode().iloc[0])
team_of = p.groupby("player_id").team_shortname.first()
BU = ["build_up", "create"]
def rel(df, col, mh=15, by="player"):
    df = df[df[col].notna()]
    r = split_half(df, col, by, mr, mh)
    t = split_half(df, col, "team_shortname", mr, 1, within=None)
    return {"player_r": r["split_half_r"], "player_reliability": r["full_sample_reliability"], "players": r["n"], "team_r": t["split_half_r"]}
R = {}
# chosen passes in build-up/create
c = d[d.chosen.astype(bool) & d.phase.isin(BU)].copy() if "phase" in d else d[d.chosen.astype(bool)].copy()
c["line_break"] = c[["first_line_break", "second_last_line_break", "last_line_break"]].fillna(False).astype(bool).any(axis=1).astype(float)
c["bypassed"] = c.n_opponents_bypassed
c["switch"] = ((c.opt_y - c.passer_y).abs() >= 25).astype(float)
c["width_pass_from"] = c.passer_abs_y
dd = d.assign(lb_opt=d[["first_line_break", "second_last_line_break", "last_line_break"]].fillna(False).astype(bool).any(axis=1))
has_lb = dd.groupby("decision_id").lb_opt.any()
avail = c[c.decision_id.map(has_lb).fillna(False).astype(bool)]
print("chosen", len(c), "with a line-break option", len(avail))
R["passes"] = {k: rel(c, k) for k in ["line_break", "bypassed", "switch", "width_pass_from"]}
R["passes"]["line_break_when_available"] = rel(avail.assign(lb=avail.line_break), "lb")
# possessions in build-up/create
b = p[p.team_in_possession_phase_type.isin(BU)].copy()
b["carry_f"] = b.carry.astype(float)
b["carry_dist"] = b.distance_covered.where(b.carry == 1)
b["one_touch"] = (b.duration <= 0.5).astype(float)
b["give_and_go"] = b.initiate_give_and_go.astype(float) if b.initiate_give_and_go.notna().any() else np.nan
b["line_gain"] = b.delta_to_last_defensive_line_gain
b["drop_back"] = None
R["possessions"] = {k: rel(b, k) for k in ["carry_f", "carry_dist", "line_gain", "give_and_go", "separation_gain"] if k in b and b[k].notna().sum() > 100}
# off-ball runs from raw dynamic events, during own build-up/create
runs = []
for f in glob.glob("dl/opendata/data/matches/*/*_dynamic_events.csv"):
    e = pd.read_csv(f, low_memory=False, usecols=lambda x: x in {"match_id", "event_type", "event_subtype", "player_id", "player_name", "team_shortname",
                                                                  "team_in_possession_phase_type", "targeted", "received", "dangerous", "player_position"})
    runs.append(e[(e.event_type == "off_ball_run") & e.team_in_possession_phase_type.isin(BU)])
r = pd.concat(runs)
r["player"] = r.player_name; r["pos_group"] = r.player_id.map(pos)
r = r[r.pos_group.notna()]
r["behind"] = r.event_subtype.isin(["behind", "run_ahead_of_the_ball"]).astype(float)
r["short"] = r.event_subtype.isin(["coming_short", "dropping_off", "support"]).astype(float)
r["wide"] = r.event_subtype.isin(["pulling_wide", "overlap", "underlap", "pulling_half_space"]).astype(float)
r["served"] = r.targeted.astype(float)
r["dangerous_run"] = r.dangerous.astype(float)
R["runs_n"] = int(len(r))
R["runs"] = {k: rel(r, k) for k in ["behind", "short", "wide", "served", "dangerous_run"]}
# runs per match (volume) — per team only (player minutes unknown here)
rv = r.groupby(["team_shortname", "match_id"]).size().rename("runs").reset_index()
R["team_runs_per_match"] = split_half(rv, "runs", "team_shortname", mr, 1, within=None)["split_half_r"]
# team shape from phases of play (build-up/create)
ph = pd.concat([pd.read_csv(f) for f in glob.glob("dl/opendata/data/matches/*/*_phases_of_play.csv")])
ph = ph[ph.team_in_possession_phase_type.isin(["build_up"])].rename(columns={"team_in_possession_shortname": "team_shortname"})
R["team_shape_buildup"] = {k: split_half(ph, k, "team_shortname", mr, 1, within=None)["split_half_r"]
                           for k in ["team_in_possession_width_start", "team_in_possession_length_start", "duration", "n_player_possessions_in_phase"]}
R["team_shape_values"] = ph.groupby("team_shortname")[["team_in_possession_width_start", "team_in_possession_length_start", "duration"]].mean().round(1).to_dict("index")
json.dump(R, open("out11/screen_extras.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "team_shape_values"}, indent=1, default=str))
