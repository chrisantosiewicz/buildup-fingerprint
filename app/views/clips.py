"""Clips: moments worth showing in a video session, each one replayable."""

import streamlit as st

from lib import data, ui

ui.need("clips")
s = ui.app()
ui.link(st, "views/replay.py", label="Back to Pass replay", icon=":material/arrow_back:")
st.title("Moments to watch")
st.caption("Moments worth showing in a video session: match, half and clock to find them in the footage. Select one "
           "to open it on the pitch. Creator moments are where the player improved their own options on the ball.")

clips = data.name_matches(data.link_clips(s.res["clips"], s.res["options"] if s.res.has("options") else None), s.res)
kinds = {"creator": "Made their own option", "missed_option": "Missed a better option",
         "right_back_pass": "Right back pass under pressure"}
c1, c2 = st.columns(2)
kind = c1.selectbox("Kind", list(kinds), format_func=kinds.get)
teams = ["All"] + sorted(clips["team"].unique())
team = c2.selectbox("Team", teams)
c = clips[(clips["kind"] == kind) & ((clips["team"] == team) if team != "All" else True)]
c = c.sort_values("value_mG", ascending=False).copy()
# creator rows read "carried the ball: EPV +255.3 mG, options ahead +1"; the value column already holds the mG
cr = c["what"].astype(str).str.extract(r"^(?P<act>[^:]+): EPV [+-][\d.]+ mG, options ahead \+?(?P<n>-?\d+)$")
has = cr["act"].notna()
if has.any():
    c.loc[has, "what"] = [a + (f", {n} more passing option{'s' if n != 1 else ''} ahead" if n > 0 else "")
                          for a, n in zip(cr.loc[has, "act"], cr.loc[has, "n"].astype(int))]
ev = st.dataframe(c[["match", "period", "clock", "team", "player", "value_mG", "what", "decision_id"]].rename(
                      columns={"period": "half"}),
                  hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                  column_config={"decision_id": None, "half": st.column_config.NumberColumn(width="small"),
                                 "clock": st.column_config.TextColumn(width="small"),
                                 "what": st.column_config.TextColumn("what happened"),
                                 "value_mG": st.column_config.NumberColumn(
                                     "value (mG)", format="%+.1f", width="small",
                                     help="How big the moment is, in milli-goals (10 mG = a 1% chance of a goal). For "
                                          "'made their own option' it is the possession value gained on the ball.")})
if ev.selection.rows:
    did = c.iloc[ev.selection.rows[0]]["decision_id"]
    if did is not None and str(did) != "<NA>":
        st.session_state["replay_decision"] = did
        st.switch_page("views/replay.py")
    else:
        st.warning("This moment could not be matched to a pass in the option table.")
st.caption("Select a row to open it in the pass replay" + ("" if s.res.has("options") else " (needs the option table)") + ".")
