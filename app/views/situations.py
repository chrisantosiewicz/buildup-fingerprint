"""Situations: the moments a coach asks about, in five areas. Numbers come from scripts/situations.py."""

import pandas as pd
import streamlit as st

from lib import charts, ui

BLUE, ORANGE, AQUA, MUTED = charts.BLUE, charts.ORANGE, charts.AQUA, charts.MUTED
LIGHT = "#a9cbf1"
THIRD_COL = {"own": ORANGE, "middle": BLUE, "final": AQUA}
PRESS4 = ["none", "low", "medium", "high"]

s = ui.app()
st.title("Situations")
sit = s.res.summaries.get("situations")
if not sit:
    st.info("This page needs `situations.json` in the results folder. Run `python scripts/situations.py --data "
            "<opendata/data> --results <results>` after the pipeline (see README).")
    st.stop()

st.caption("Open play, 20 A-League matches. Thirds by where the passer is. *Progress* = the team reaches the next "
           "third (or shoots, or gets into the box) within 10 s. *Counter* = a dangerous counter conceded: a box entry "
           "or shot within 10 s of losing the ball. *Best option* = the value model's best option (the formula is on "
           "Start here). Every chart shows its counts; small groups are direction, not proof.")


def df(*keys) -> pd.DataFrame:
    d = sit
    for k in keys:
        d = d[k]
    return pd.DataFrame(d)


def section(question: str, takeaway: str):
    st.markdown(f"#### {question}")
    st.markdown(f"**{takeaway}**")


tabs = st.tabs(["Under pressure", "Keeper and first phase", "Through midfield", "Final third", "After losing it"])

# ---------------------------------------------------------------- 1. under pressure
with tabs[0]:
    third = st.segmented_control("Where on the pitch", ["own", "middle", "final"], default="own",
                                 format_func=lambda t: f"{t} third", key="press_third") or "own"

    m = df("pressure", "margin").set_index("press").reindex(["none/low", "medium", "high"]).reset_index()
    ratio = m.margin_mG.iloc[-1] / m.margin_mG.iloc[0]
    section("What does pressure change?",
            f"Under pressure there's usually one clearly right pass: the gap between the best and second-best option "
            f"is about {ratio:.1f} times what it is when nobody is pressing.")
    a, b = st.columns([1, 1.4])
    a.plotly_chart(charts.grouped_bars(m, "press", [("margin_mG", "best minus second-best option (mG, median)", BLUE)],
                                       pct=False, ytitle="best minus second-best option (mG)", height=320), width="stretch")
    op = df("pressure", "options")
    op = op[op.third == third].pivot(index="press", columns="dir", values=["completion", "cost_mG", "options"])
    tbl = pd.DataFrame({f"{d} arrives": op["completion"][d] for d in ["back", "sideways", "forward"]})
    for d in ["back", "forward"]:
        tbl[f"{d} cost if lost (mG)"] = op["cost_mG"][d]
    b.markdown(f"Every option a passer had, {third} third (chance it arrives, and expected cost of losing it)")
    tbl = tbl.reindex(["none/low", "medium", "high"])
    shown = pd.DataFrame({c: [f"{v:.0%}" if "arrives" in c else f"{v:.1f}" for v in tbl[c]] for c in tbl},
                         index=[f"{p} press" for p in tbl.index]).T
    shown.index.name = ""
    b.dataframe(shown, width="stretch")

    st.divider()
    take = {"own": "In your own third, under a high press, the back pass is often the right call.",
            "middle": "In midfield, going back gives away what the press left open: forward is the best option more often.",
            "final": "Near the box every direction can be right; the best option depends on the moment."}[third]
    section("Is going back a cop-out?", take)
    db = df("pressure", "direction_best")
    db = db[db.third == third]
    a, b = st.columns(2)
    for col, (y, ttl, pct) in zip((a, b), [("best", "pass played was the best option", True),
                                          ("vs_avg_mG", "value vs average option (mG)", False)]):
        fig = charts.grouped_bars(db.pivot(index="press", columns="dir", values=y).reindex(["none/low", "medium", "high"])
                                  .reset_index().rename(columns={"press": "pressure"}), "pressure",
                                  [("back", "back", ORANGE), ("sideways", "sideways", MUTED), ("forward", "forward", BLUE)],
                                  pct=pct, ytitle=ttl, height=340)
        col.plotly_chart(fig, width="stretch")

    st.divider()
    section("When do I go through anyway?",
            f"Short (≤{sit['notes']['short_m']} m) and nobody within {sit['notes']['lane_m']} m of the lane: play it. "
            + ("Long and contested in your own third arrives half the time, gains nothing over going back, and is "
               "where the counters come from." if third == "own" else
               "In midfield, forward beats going back even when it's contested." if third == "middle" else
               "In the final third the same cue holds, with fewer passes to go on."))
    cu = df("pressure", "cues")
    cu = cu[cu.third == third]
    base = df("pressure", "back_baseline").set_index("third")
    # data keys stay as written by scripts/situations.py; what they mean: neither cue / exactly one / both
    CUE_LABEL = {"long or crowded": "long and crowded", "short or clean": "short or clean, not both",
                 "short and clean": "short and clean"}
    cu["label"] = [f"{CUE_LABEL.get(c, c)}<br>n={n}, {int(k)} counter{'s' if k != 1 else ''}"
                   for c, n, k in zip(cu.cue, cu.n, cu.counters)]
    order = [l for c in ["long or crowded", "short or clean", "short and clean"] for l in cu.label
             if l.startswith(CUE_LABEL[c] + "<br>")]
    st.plotly_chart(charts.grouped_bars(cu, "label", [("arrived", "forward pass arrived", LIGHT),
                                                      ("progress", "team moved up a third within 10 s", BLUE)],
                                        hline=(base.loc[third, "progress"], f"played back instead: moved up "
                                               f"{base.loc[third, 'progress']:.0%} (n={int(base.loc[third, 'n'])})"),
                                        xorder=order, height=380), width="stretch")
    st.caption("Forward passes actually played under a high press. *Short* = 15 m or less. *Clean lane* = no defender "
               "within 2 m of the line of the pass, from tracking 0.3 s before the pass. Long and crowded = neither "
               "cue; short or clean, not both = exactly one of the two.")

    st.divider()
    section("Do my players read it well?",
            "Pressed, players find the value model's best option far more often than a random pick would. Unpressed in midfield, "
            "they pick it no more often than chance, and recycle when the forward pass is on.")
    rd = df("pressure", "read")
    a, b = st.columns(2)
    a.plotly_chart(charts.lines(rd, "press4", "lift_pts", "third", THIRD_COL, PRESS4,
                                "points above a random pick", zero="random pick"), width="stretch")
    fw = df("pressure", "forward_wanted").set_index("press4").reindex(PRESS4).reset_index()
    b.plotly_chart(charts.grouped_bars(fw, "press4", [("best_forward", "the best option was forward", BLUE),
                                                      ("played_forward", "the pass played was forward", ORANGE)],
                                       height=340), width="stretch")
    st.caption("Before calling the quiet moments mistakes: the model looks one pass ahead, and patient recycling can "
               "be deliberate (see *Through midfield: nothing on?*).")

    st.divider()
    cr = df("pressure", "carry")
    cr = cr[cr.third == third].set_index("carry").reindex(["released", "carried"]).reset_index()
    lk = df("pressure", "loss_kind_danger")
    lk = lk[lk.third == third].set_index("kind")
    rel, car = cr.iloc[0], cr.iloc[1]
    gap = (rel.lost - car.lost) * 100
    more = "less" if gap >= 0 else "more"
    section("Carry out of pressure, or release?",
            f"Under a high press in build-up, players who carried lost it {abs(gap):.0f} percentage points {more} often "
            f"than players who released ({car.lost:.0%} vs {rel.lost:.0%}). Carrying swaps a misplaced pass for the "
            "risk of being tackled on the ball.")
    st.markdown("*Carried* = the player on the ball moved at least 2 m with it before passing or losing it "
                "(SkillCorner's carry flag; typical carry 6 m over 2 s). *Released* = moved under 2 m, usually a "
                "one- or two-touch pass (median 0.5 s on the ball). Both start under a high press in build-up or "
                "create. *Lost on the ball* = tackled or dispossessed before passing; *lost on the pass* = the pass "
                "was cut out or went astray.")
    a, b = st.columns(2)
    a.plotly_chart(charts.grouped_bars(cr, "carry", [("lost_on_ball", "lost on the ball (tackled)", ORANGE),
                                                     ("lost_on_pass", "lost on the pass", LIGHT)],
                                       barmode="stack", ytitle="lost it", height=340), width="stretch")
    b.plotly_chart(charts.grouped_bars(cr, "carry", [("chance_per_100", "losses that became a chance, per 100", ORANGE)],
                                       pct=False, ytitle="chances per 100 losses", height=340), width="stretch")
    if {"tackled on the ball", "misplaced or cut-out pass"} <= set(lk.index):
        t_, p_ = lk.loc["tackled on the ball"], lk.loc["misplaced or cut-out pass"]
        st.markdown(f"**Is a tackle worse than a bad pass?** In the {third} third, losing it on the ball became a chance "
                    f"{t_.chance:.0%} of the time (n={int(t_.n)}), against {p_.chance:.0%} for a lost pass (n={int(p_.n)}), "
                    "all build-up pressure levels. A tackle hurts more than a lost pass, but carriers lose it less "
                    "often, so the chances conceded per possession come out about even.")
    st.caption(" · ".join(f"{r.carry}: n={r.n}, {int(r.losses)} losses, {int(r.chance_losses)} became a chance"
                          for r in cr.itertuples())
               + ". Single digits behind the chance rates, so read them as direction. Players choose to carry when "
               "there's room, so this is a description, not a rule.")

# ---------------------------------------------------------------- 2. keeper
with tabs[1]:
    k = sit["keeper"]
    section("Short or long from the keeper?",
            "Short keeps it and gets further. A long ball from the keeper is back with the opponent within 10 s six "
            "times in ten, and reaches midfield half as often.")
    bl = df("keeper", "by_length")
    order = ["short (under 30 m)", "medium (30-45 m)", "long (45 m+)"]
    st.plotly_chart(charts.grouped_bars(bl, "length", [("arrived", "pass arrived", LIGHT),
                                                       ("reached_middle", "reached the middle third within 10 s", BLUE),
                                                       ("lost10", "lost it within 10 s", ORANGE)], xorder=order, height=380),
                    width="stretch")
    st.caption(" · ".join(f"{r.length}: n={r.n}, {int(r.counters)} counters" for r in bl.set_index("length").reindex(order).reset_index().itertuples())
               + ". Keepers go long more when the short option is covered, so part of this is the situation. "
               "Pressed keepers show the same order: see below.")
    with st.expander("When the keeper is pressed"):
        st.dataframe(df("keeper", "by_length_pressed"), hide_index=True, width="stretch")
    t = df("keeper", "teams").sort_values("short_share")
    st.markdown(f"**Teams:** the more a team's keeper plays short, the less often it loses the ball within 10 s "
                f"(r {k['teams_r_short_vs_lost10']:+.2f} over 13 teams).")
    st.dataframe(t.rename(columns={"team_shortname": "team", "n": "keeper possessions", "short_share": "played short",
                                   "lost10": "lost it within 10 s", "reached_middle": "reached midfield within 10 s"}),
                 hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ["played short", "lost it within 10 s", "reached midfield within 10 s"]})

    st.divider()
    g = k["goals_after_buildup_loss"]
    section("Where the first phase goes wrong",
            f"Being dispossessed in your own third is the costliest way to lose it in build-up. Of the {g['total']} "
            f"goals that followed a build-up loss, {sum(v for p, v in g['by_position'].items() if p.endswith('CB') or p == 'GK')} "
            "came from a centre-back or the keeper.")
    fl = df("keeper", "first_phase_losses")
    fl["label"] = fl.third + " third<br>" + fl.lost_by.str.replace("_", " ") + "<br>n=" + fl.n.astype(str)
    st.plotly_chart(charts.grouped_bars(fl.sort_values("chance", ascending=False), "label",
                                        [("chance", "became a chance for the opponent", ORANGE)],
                                        ytitle="losses that became a chance", height=360), width="stretch")

# ---------------------------------------------------------------- 3. midfield
with tabs[2]:
    rd = df("pressure", "read")
    mid = rd[(rd.third == "middle")].set_index("press4")
    section("The quiet moments",
            f"Unpressed in midfield, players pick the value model's best option {abs(mid.loc['none', 'lift_pts']):.0f} percentage points less often "
            f"than a random pick would (n={int(mid.loc['none', 'n']):,}). Under a high press they beat it by "
            f"{mid.loc['high', 'lift_pts']:.0f} points. "
            "This is where most of the value is left.")
    st.markdown("See *Under pressure: Do my players read it well?* for the chart, split by third.")

    st.divider()
    section("Nothing on? Wait 2 to 3 seconds",
            "With no option ahead, holding 2 to 3 seconds makes one appear three times as often as passing it "
            "on in under a second, without losing it more.")
    no = df("midfield", "no_option")
    st.plotly_chart(charts.grouped_bars(no, "hold", [("option_appeared", "an option ahead appeared", BLUE),
                                                     ("lost", "lost it", ORANGE)],
                                        xorder=["under 1 s", "1-2 s", "2-3 s", "3 s or more"], height=340), width="stretch")
    st.caption("Build-up and create possessions that started with no passing option ahead: "
               + ", ".join(f"{r.hold} n={r.n}" for r in no.set_index('hold').reindex(['under 1 s', '1-2 s', '2-3 s', '3 s or more']).reset_index().itertuples() if pd.notna(r.n)) + ".")

    st.divider()
    section("The routine ball that gets cut out",
            "The unpressured back or square pass is almost never lost, but when it is, about one in five becomes "
            "a chance, because the team has spread out to receive it.")
    rb = df("midfield", "routine_ball")
    rb["label"] = rb.dir + "<br>" + rb.press2.str.replace(" / ", "/") + " pressure<br>lost " + rb.losses.astype(int).astype(str) + " of " + rb.n.astype(str)
    st.plotly_chart(charts.grouped_bars(rb, "label", [("lost", "lost it", LIGHT), ("chance_if_lost", "when lost, became a chance", ORANGE)],
                                        height=360), width="stretch")
    st.caption("Small numbers behind the chance rates (18 and 17 losses for the unpressured back and square balls): "
               "say 'about one in five', not a precise rate.")

# ---------------------------------------------------------------- 4. final third
with tabs[3]:
    ft = sit["final_third"]
    pb = ft["picked_best_shot"]
    section("Does the best option still matter near goal?",
            f"Yes: when players picked the value model's best option in the final third, a shot followed within 10 s "
            f"{pb['picked']:.0%} of the time, against {pb['not_picked']:.0%} otherwise (n={pb['n']:,}).")
    kd = df("final_third", "kinds")
    st.plotly_chart(charts.grouped_bars(kd.sort_values("shot10", ascending=False), "kind",
                                        [("arrived", "pass arrived", LIGHT), ("shot10", "shot within 10 s", BLUE)], height=340),
                    width="stretch")
    st.caption("Cut-back = a pass into the box played backwards. " + ", ".join(f"{r.kind} n={r.n}" for r in kd.itertuples()) + ".")

    st.divider()
    section("Play it into the box, or keep it?",
            "When a pass into the box is likely to arrive (60%+), playing it leads to a shot about 1.5 times as "
            "often. When it's unlikely (under 40%), it's lost twice as often for no more shots.")
    bo = df("final_third", "box_option")
    bo = bo.pivot(index="band", columns="took", values="shot10").reindex(["under 40%", "40-60%", "60-80%", "80%+"]).reset_index()
    st.plotly_chart(charts.grouped_bars(bo, "band", [("kept it outside", "kept it outside", MUTED),
                                                     ("played into the box", "played into the box", BLUE)],
                                        ytitle="shot within 10 s", height=340), width="stretch")
    st.caption("Decisions with at least one option in the box, by that option's chance of arriving (my completion model).")

# ---------------------------------------------------------------- 5. losing it
with tabs[4]:
    sh = sit["losing"]["buildup_share"]
    section("Where losing it hurts",
            f"Build-up losses are {sh['turnovers']:.0%} of turnovers but {sh['chances']:.0%} of the chances conceded "
            f"after one, and {sh['goals']:.0%} of the goals.")
    ph = df("losing", "by_phase")
    ph = ph[ph.n >= 100].sort_values("chance", ascending=False)
    ph["label"] = ph.loss_phase_type.str.replace("_", " ") + "<br>n=" + ph.n.astype(str)
    st.plotly_chart(charts.grouped_bars(ph, "label", [("chance", "became a chance for the opponent", ORANGE)],
                                        ytitle="losses that became a chance", height=320),
                    width="stretch")
    st.caption("Phase of play when the ball was lost, as labelled by SkillCorner: build up = playing out from the back; "
               "create = moving it through midfield; finish = around the final third; direct = going forward early; "
               "chaotic and disruption = broken, unsettled play. Phases with fewer than 100 losses are left out.")

    st.divider()
    section("Which failed passes get punished?",
            "Half the failed build-up passes ignored a better option, and those were long shots to begin with "
            "(44% to arrive, against 67%). Once lost, both kinds became a chance about as often (9% vs 7%).")
    fp = df("losing", "failed_passes")
    fp["type"] = fp["type"].str.replace("played V's best option", "played the value model's best option", regex=False)
    st.plotly_chart(charts.grouped_bars(fp, "type", [("completion", "chance it would arrive (model)", LIGHT),
                                                     ("chance", "became a chance for the opponent", ORANGE)], height=320),
                    width="stretch")

    st.divider()
    section("What didn't matter",
            "How many players a team kept behind the ball when it lost it added nothing to how dangerous the counter "
            "was, once you know where the ball was lost and won (2,701 turnovers, tested on matches the model hadn't seen).")
    st.caption("A tested null result. Details in the repo: docs/rest_defense.md.")
