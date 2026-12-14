"""Squad view: every player in one team on one screen, for a coach preparing a session."""

import pandas as pd
import streamlit as st

from lib import charts, narrative, profiles, ui

ui.need("players", "reliability")
s = ui.app()
fp = s.players

ui.link(st, "views/players.py", label="Back to Players", icon=":material/arrow_back:")
st.title("Squad view")
st.caption("Each player against their own position across the league. The sentence and risk profile describe "
           "how they play, which shows after a few games; quality is in tiers, and most players sit in the middle "
           "with 20 matches of data. Open a player for the ranges.")
team = st.selectbox("Team", sorted(fp["team"].unique()))
squad = s.profiles[s.profiles["team"] == team]
if not len(squad):
    st.stop()


def cell(metric: str) -> pd.DataFrame:
    d = squad[squad["metric"] == metric].set_index("player")
    return d


rows = []
for p, r in fp[fp["team"] == team].sort_values(["pos_group", "n_decisions"], ascending=[True, False]).iterrows():
    out = {"player": p, "position": r["pos_group"], "decisions": int(r["n_decisions"])}
    top = narrative.player_notes(s.profile(p), s.claims, p, limit=1)
    out["In a sentence"] = narrative.sentence(p, top) if top else "Near the position average on everything I can trust."
    get = {m: cell(m) for m in ["provider", "decision_quality", "execution", "forwardness", "risk"]}
    if p in get["provider"].index:
        out["Creation (provider)"] = get["provider"].at[p, "tier"]
        out["Creation (provider) range"] = f"{get['provider'].at[p, 'lo']:.0%}–{get['provider'].at[p, 'hi']:.0%}"
    for m, col in [("execution", "Execution")]:
        if p in get[m].index:
            e = get[m].loc[p]
            out[col] = e["estimate"] * 100
            out[col + " range"] = f"{e['lo']:.0%}–{e['hi']:.0%}"
    if p in get["decision_quality"].index:
        out["Decision quality"] = get["decision_quality"].at[p, "tier"]
    if p in get["forwardness"].index and p in get["risk"].index:
        f, k = get["forwardness"].loc[p], get["risk"].loc[p]
        E = lambda x: profiles.Estimate(x["observed"], x["estimate"], x["lo"], x["hi"], x["p_above"], x["player_reliability"])  # noqa: E731
        name, sure = profiles.risk_quadrant(E(f), E(k))
        out["Risk profile"] = f"{name} ({sure})"
    rows.append(out)
table = pd.DataFrame(rows)
# style first (what a coach can use from a few games), quality after, with its range left to the profile
order = ["player", "position", "In a sentence", "Risk profile", "Creation (provider)", "Decision quality",
         "Execution", "decisions"]
table = table[[c for c in order if c in table]]
cfg = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%.0f")
       for c in ["Execution"] if c in table}
cfg["Execution"] = st.column_config.ProgressColumn("Execution", min_value=0, max_value=100, format="%.0f",
                                                   help="Completion above expected, as a percentile within the "
                                                        "position. Low confidence per player.") if "Execution" in table else None
cfg = {k: v for k, v in cfg.items() if v is not None}
ev = st.dataframe(table, hide_index=True, width="stretch", column_config=cfg, on_select="rerun",
                  selection_mode="single-row")
if ev.selection.rows:
    st.query_params["player"] = table.iloc[ev.selection.rows[0]]["player"]
    st.switch_page("views/players.py")
st.caption("Select a player to open their full profile.")

st.markdown("**Risk profile of the squad**")
wide = squad[squad["metric"].isin(["forwardness", "risk"])].pivot(index="player", columns="metric",
                                                                   values=["estimate", "lo", "hi"])
if len(wide):
    wide.columns = [m if k == "estimate" else f"{m}_{k}" for k, m in wide.columns]
    fig = charts.risk_quadrant(wide.dropna(), player="")
    d0 = fig.data[0]
    fig.data[0].update(mode="markers+text", marker=dict(size=11, color=charts.BLUE),
                       textposition=charts.label_positions(d0.x, d0.y, list(d0.text), xr=(0, 100), yr=(-14, 114),
                                                           char_w=0.009, h=0.05))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Risk accepted has reliability {s.claims['risk'].reliability:.2f} per player, so positions on the "
               "vertical axis are tentative. Forwardness is steadier.")
