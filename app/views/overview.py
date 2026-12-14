"""Start here: three findings, each with its chart and the page that shows it, and a way in for coaches and analysts."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import charts, ui

s = ui.app()
st.title("Build-Up Explorer")
st.markdown("**Should he have played the other pass?** I valued every passing option in 20 A-League matches "
            "(SkillCorner tracking and events) by what it's worth to the team, and checked which of those numbers "
            "hold up from one match to the next. Here is what I found, and where to look.")

ev = s.res.summaries.get("evidence", {})
sit = s.res.summaries.get("situations", {})

# The foundation: every option value starts from "will it arrive?", so say up front how good that number is.
comp = s.res.summary("buildup", "completion_model", "auc") or {}
cal = ev.get("calibration", {}).get("tracking_model", {})
if comp.get("with_tracking") and comp.get("skillcorner_xpass"):
    st.info(f"**It all starts with one question: will the pass arrive?** SkillCorner's xPass ranks completed above "
            f"failed passes with an AUC of {comp['skillcorner_xpass']:.3f}. SkillCorner doesn't publish how xPass is "
            "built, but adding my own tracking features on top of it (how crowded the receiver and the passing lane "
            "are, and how fast defenders are closing, 0.3 s before the ball is played) raises that to "
            f"**{comp['with_tracking']:.3f}**, tested only on matches the model never saw"
            + (f", and its probabilities land within {cal['expected_calibration_error'] * 100:.1f} percentage points "
               "of what happened on average" if cal else "")
            + ". That chance is the *c* in the formula below, so every option value in this app rests on it.",
            icon=":material/my_location:")


def mini(fig: go.Figure, height: int = 230) -> go.Figure:
    fig.update_layout(height=height, showlegend=False, margin=dict(l=0, r=0, t=10, b=0), font=charts.FONT,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(visible=False), xaxis=dict(tickfont=dict(size=11)))
    fig.update_xaxes(tickangle=0)
    return fig


def bars(x, y, colors, text) -> go.Figure:
    return mini(go.Figure(go.Bar(x=x, y=y, marker_color=colors, text=text, textposition="outside", cliponaxis=False)))


cols = st.columns(3, gap="large")

# 1. picking the best option pays off
with cols[0], st.container(border=True):
    st.markdown("##### 1 · The value model's best option pays off")
    ss = ev.get("same_situation", {})
    gap, ci = ss.get("within_stratum_gap_outcome_prog_10s"), ss.get("within_stratum_gap_outcome_prog_10s_95ci")
    q = s.res.summary("buildup", "validation", "progress_rate_by_V_quintile")
    if q:
        v = list(q.values())
        st.plotly_chart(bars(["lowest", "2nd", "3rd", "4th", "highest"], v,
                             [charts.LEVEL_COLOR["low"]] * 4 + [charts.BLUE], [f"{x:.0%}" for x in v]),
                        width="stretch", config={"displayModeBar": False})
        st.caption("How often the team progressed within 10 s, with every pass split into five equal groups by its option value")
    if gap:
        st.markdown(f"In the **same situation** (phase, third, pressure, options and score), playing the value "
                    f"model's best option led to progress **{gap * 100:.1f} percentage points more often** "
                    f"(95% interval {ci[0] * 100:.1f}–{ci[1] * 100:.1f}), and to fewer counters.")
    ui.link(st, "views/replay.py", label="See any pass, every option valued", icon=":material/arrow_forward:")

# 2. what to do under a press
with cols[1], st.container(border=True):
    st.markdown("##### 2 · Under a press: short and clean, play it")
    cues = pd.DataFrame(sit.get("pressure", {}).get("cues", []))
    if len(cues):
        c = cues[cues.third == "own"].set_index("cue").reindex(["long or crowded", "short or clean", "short and clean"])
        st.plotly_chart(bars(["long and<br>crowded", "one of<br>the two", "short and<br>clean"], c["arrived"],
                             [charts.ORANGE, charts.LEVEL_COLOR["tier"], charts.BLUE],
                             [f"{x:.0%}" for x in c["arrived"]]), width="stretch", config={"displayModeBar": False})
        st.caption("Forward passes under a high press in your own third: how often they arrived. Short = 15 m or "
                   "less; clean = no defender within 2 m of the passing lane.")
        st.markdown(f"A **short pass with nobody near the lane** arrives {c.at['short and clean', 'arrived']:.0%} of "
                    f"the time. **Long and contested** is a coin flip ({c.at['long or crowded', 'arrived']:.0%}), "
                    f"gains nothing over going back, and is where "
                    f"{int(c.at['long or crowded', 'counters'])} of the "
                    f"{int(c['counters'].sum())} counters came from.")
    ui.link(st, "views/situations.py", label="Situations",
                 icon=":material/arrow_forward:")

# 3. know which numbers to trust
with cols[2], st.container(border=True):
    st.markdown("##### 3 · Know which numbers to trust")
    rel = s.res["reliability"] if s.res.has("reliability") else None
    if rel is not None:
        pick = {"long_share": "Long<br>passes", "carry_share": "Carries", "provider": "Provider",
                "decision_quality": "Decision<br>quality", "execution": "Execution"}
        r = rel.set_index("metric").reindex([m for m in pick if m in set(rel["metric"])])
        r = r[r["player_reliability"].notna()]
        x = [pick[m] for m in r.index]
        y = r["player_reliability"].clip(lower=0)
        # colour by what the app actually claims (Method page), so a capped metric like provider reads as tiers here too
        col = [charts.LEVEL_COLOR[s.claims[m].level] if m in s.claims else
               charts.BLUE if v >= 0.5 else charts.LEVEL_COLOR["tier"] if v >= 0.3 else charts.LEVEL_COLOR["low"]
               for m, v in zip(r.index, y)]
        f = bars(x, y, col, [f"{v:.2f}" for v in y])
        f.add_hline(y=0.5, line_dash="dot", line_color=charts.MUTED)
        st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
        st.caption("How well a player's number in odd matches predicts it in even matches (dark blue: ranked; light blue: tiers; dotted line: reliability 0.5)")
    gn = ev.get("games_needed", {}).get("median_games_per_player_today")
    st.markdown("Style (how a player passes) is clear after a few games; quality (how well) isn't, so the app shows "
                "quality as **above / around / below average** instead of a ranking"
                + (f". A typical player here has about {gn:.0f} games of tracking." if gn else "."))
    ui.link(st, "views/method.py", label="How reliable is this?", icon=":material/arrow_forward:")

st.divider()
st.markdown("#### How a pass is valued: the value model")
st.markdown("Every passing option gets one number, in goals, before the pass is played. The option with the highest "
            "value is **the value model's best option**, and it is what the rest of the site compares against.")
st.latex(r"\text{value} = c \times \big(\,T + \gamma \cdot P\,\big) \;-\; (1 - c) \times \kappa \cdot C")
f1, f2 = st.columns(2, gap="large")
f1.markdown("- **c:** the chance it arrives, from SkillCorner's xPass plus the space around the receiver in the tracking.\n"
            "- **T:** the threat where the receiver gets it (SkillCorner's xThreat).\n"
            "- **P:** how good the receiver's next pass will be, so a pass that opens the pitch counts.")
f2.markdown("- **C:** what losing it there costs: the chance the opponent turns it into a box entry or shot within 10 s.\n"
            "- **γ, κ:** the coach's dials. How much the next pass counts, and how much losing it is feared. Both 1.\n"
            "- **Units:** milli-goals. 10 mG = a 1% chance of a goal.")
l1, l2, _ = st.columns([1, 1, 1])
ui.link(l1, "views/replay.py", label="See it on a real pass", icon=":material/arrow_forward:")
ui.link(l2, "views/method.py", label="Does each part hold up?", icon=":material/arrow_forward:")

st.divider()
a, b = st.columns(2, gap="large")
with a:
    st.markdown("#### I'm a coach")
    st.markdown("What to do when the press comes, how to press a given team, and what each player brings.")
    ui.link(st, "views/situations.py", label="Situations", icon=":material/compress:")
    ui.link(st, "views/teams.py", label="Team styles and how to press them", icon=":material/scatter_plot:")
    ui.link(st, "views/players.py", label="Players and squads", icon=":material/person:")
with b:
    st.markdown("#### I'm an analyst")
    st.markdown("How a pass is valued, how much to fear losing it, and the checks behind every claim.")
    ui.link(st, "views/replay.py", label="Pass replay, with the risk dial", icon=":material/sports_soccer:")
    ui.link(st, "views/method.py", label="How reliable is this?", icon=":material/verified:")
    with st.expander("Glossary"):
        ui.glossary()

if s.res.issues:
    st.warning("Some results are missing, so some pages are limited. See *Data status* in the sidebar.")
