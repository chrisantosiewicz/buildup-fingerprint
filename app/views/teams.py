"""Team styles: the league style map, and for one team a pitch map and a "how to press them" card."""

import numpy as np
import pandas as pd
import streamlit as st

from lib import charts, narrative, ui

ui.need("team_style")
s = ui.app()
res = s.res
ts = res["team_style"]

st.title("Team styles")
ALL = "All teams"
team = st.selectbox("Pick a team", [ALL] + sorted(ts.index))

LANES = ["right wing", "right half-space", "left half-space", "left wing"]          # zy 0..3 (attacking +x, left = +y)
BANDS = ["around their own box", "the rest of their own third", "their half near halfway", "the opponent half near halfway",
         "the opponent's final third", "around the opponent's box"]  # zx 0..5


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def zone_name(zx: int, zy: int) -> str:
    return f"{BANDS[zx]}, {LANES[zy]}"


def rank_text(m: dict) -> str:
    return f"{m['rank']} of {m['of']} (league median {m['league_fmt']})"


def fmt(key: str, v: float) -> str:
    return f"{v:.0%}" if key in PCT else f"{v:.1f}" if key.endswith("_pm") else f"{v:+.2f}"


PCT = {"back_under_pressure", "long_share", "keeper_short", "keeper_lost10"}
LABELS = {"buildup_losses_pm": "Build-up losses a match", "own_third_losses_pm": "…of them in their own third",
          "chances_after_buildup_loss_pm": "Chances conceded after a build-up loss, a match",
          "keeper_short": "Keeper plays short", "keeper_lost10": "Keeper possessions lost within 10 s",
          "back_under_pressure": "Back passes under a high press", "long_share": "Long-pass share",
          "directness": "Directness (0 = league average)"}
HOW_SHORT = {"failed_pass": "failed pass", "dispossessed": "tackled", "lost_at_reception": "bad first touch"}
REGAIN = {"pass_interception": "interception", "recovery": "recovery or tackle"}
HOW = {"failed_pass": "a failed pass", "dispossessed": "being tackled on the ball",
       "lost_at_reception": "a bad first touch"}

if team != ALL:
    card = (res.summaries.get("team_card") or {}).get(team)
    have_map = all(res.has(k) for k in ("team_shape", "team_zones", "team_losses"))
    n_m = card["matches"] if card else int(ts.loc[team, "matches"]) if "matches" in ts else None
    if n_m is not None:
        st.caption(f"{team}: {n_m} match{'es' if n_m != 1 else ''} in the data."
                   + (" With this few, every team number here is a first look, not a verdict." if n_m < 4 else ""))

    # ------------------------------------------------------------ A. pitch map
    st.subheader("On the pitch")
    if not have_map:
        st.info("The pitch map needs `team_shape.csv`, `team_zones.csv` and `team_losses.csv`: run "
                "`python scripts/team_maps.py --data <opendata/data> --results <results>` after the pipeline.")
    else:
        state = st.segmented_control("Ball", ["In possession", "Out of possession"], default="In possession",
                                     key="shape_state") or "In possession"
        if state == "In possession":
            layers = ["Where they lose it", "Where their passes add value", "Where they get pressed", "Shape only"]
        else:
            layers = ["Where they press", "Where they win it back", "Shape only"]
        layer = st.segmented_control("Show", layers, default=layers[0], key=f"layer_{state}") or "Shape only"
        sh = res["team_shape"]
        slots = charts.shape_slots(sh[(sh.team == team) & (sh.state == state.lower())])
        z = res["team_zones"]
        z = z[z.team == team].copy()
        zones, zcol, dots, note = None, "", None, ""

        def per(num: str, den: str, min_n: int = 15) -> pd.Series:
            """This team's rate minus the league rate, blank where the zone has too few events."""
            return pd.Series(np.where(z[den] >= min_n, z[num] / z[den].clip(lower=1)
                                      - z[f"{num}_league"] / z[f"{den}_league"].clip(lower=1e-9), np.nan), index=z.index)

        if layer == "Where they lose it":
            bu_only = st.toggle("Build-up and create only", value=True)
            lo = res["team_losses"]
            lo = lo[lo.losing_team == team]
            if bu_only:
                lo = lo[lo.loss_phase_type.isin(["build_up", "create"])]
            dots = pd.DataFrame({"x": lo.loss_x, "y": lo.loss_y, "kind": lo.lost_by.map(HOW_SHORT),
                                 "ring": lo.dangerous_10s.astype(bool),
                                 "hover": lo.loss_player_name + " · " + lo.loss_phase_type.str.replace("_", " ")
                                 + np.where(lo.dangerous_10s, " · became a chance", "")})
            z["d"] = z["losses_pm"] - z["losses_league"]
            z["hover"] = [f"{zone_name(a, b)}<br>{p:.1f} losses a match (league {l:.1f})"
                          for a, b, p, l in zip(z.zx, z.zy, z.losses_pm, z.losses_league)]
            zones, zcol = z, "d"
            note = ("Dots: every loss (bigger with a dark ring = became a chance for the opponent within 10 s). "
                    "Shading: all open-play losses a match against the average team, orange = more, blue = fewer.")
        elif layer == "Where their passes add value":
            z["d"] = per("value_mG", "passes")
            z["hover"] = [f"{zone_name(a, b)}<br>{int(n)} passes, {d:+.1f} mG a pass vs league" if pd.notna(d) else
                          f"{zone_name(a, b)}<br>too few passes ({int(n)})" for a, b, n, d in zip(z.zx, z.zy, z.passes, z["d"])]
            zones, zcol = z, "d"
            note = ("Value of the passes played from each zone (the value model's option value, net of the risk of losing it), "
                    "per pass, against the average team from the same zone. Orange = more, blue = less. "
                    "Zones with under 15 passes are left blank.")
        elif layer == "Where they get pressed":
            z["d"] = per("pressed", "passes")
            z["hover"] = [f"{zone_name(a, b)}<br>{p / max(n, 1):.0%} of their passes under a high press "
                          f"(league {pl / max(nl, 1e-9):.0%})"
                          for a, b, p, n, pl, nl in zip(z.zx, z.zy, z.pressed, z.passes, z.pressed_league, z.passes_league)]
            zones, zcol = z, "d"
            note = "Share of this team's passes played under a high press, against the average team. Orange = pressed more."
        elif layer == "Where they press":
            z["d"] = per("opp_pressed", "opp_passes")
            z["hover"] = [f"{zone_name(a, b)}<br>{p / max(n, 1):.0%} of opponent passes here made under a high press "
                          f"(league {pl / max(nl, 1e-9):.0%}, {int(n)} passes)"
                          for a, b, p, n, pl, nl in zip(z.zx, z.zy, z.opp_pressed, z.opp_passes, z.opp_pressed_league,
                                                        z.opp_passes_league)]
            zones, zcol = z, "d"
            note = ("Shading: of the opponent's passes played in each zone, the share this team had under a high "
                    "press, against the average team. Orange = they press harder there. Drawn from this team's side: "
                    "the right of the map is the opponent's goal.")
        elif layer == "Where they win it back":
            lo = res["team_losses"]
            lo = lo[lo.regaining_team == team] if "regaining_team" in lo else lo.iloc[0:0]
            dots = pd.DataFrame({"x": lo.regain_x, "y": lo.regain_y,
                                 "kind": lo.regain_type.map(REGAIN).fillna("won back"),
                                 "ring": lo.dangerous_10s.astype(bool),
                                 "hover": lo.regain_player_name.fillna("") + " · " + lo.regain_type.str.replace("_", " ")
                                 + np.where(lo.dangerous_10s, " · led to a chance", "")})
            z["d"] = z["regains_pm"] - z["regains_league"]
            z["hover"] = [f"{zone_name(a, b)}<br>{p:.1f} regains a match (league {l:.1f})"
                          for a, b, p, l in zip(z.zx, z.zy, z.regains_pm, z.regains_league)]
            zones, zcol = z, "d"
            note = ("Dots: every open-play regain (bigger with a dark ring = led to a chance within 10 s). "
                    "Shading: regains a match against the average team, orange = more.")
        st.plotly_chart(charts.team_pitch(slots, zones, zcol, losses=dots), width="stretch")
        st.caption(f"Average position {'in' if state == 'In possession' else 'out of'} possession, during the "
                   f"{'team' if state == 'In possession' else 'opponent'}'s build-up and "
                   "create phases, from tracking (attacking left to right; positions off camera are estimated). "
                   "One dot per position, labelled with its role; hover for the player who played it most. " + note)

    # ------------------------------------------------------------ B. scouting card
    st.subheader("How to press them")
    if not card:
        st.info("The scouting card needs `team_card.json`: run `scripts/team_maps.py`.")
    else:
        m = card["metrics"]
        for k, v in m.items():
            v["league_fmt"] = fmt(k, v["league"])
        lines = []
        if "keeper_short" in m:
            ks, kl = m["keeper_short"], m.get("keeper_lost10")
            lines.append(f"**The keeper** goes short {ks['value']:.0%} of the time ({ordinal(ks['rank'])} of {ks['of']} teams for going short)" + (f", and {kl['value']:.0%} of keeper possessions are back with the opponent "
                                           f"within 10 s (league {kl['league']:.0%})." if kl else "."))
        bl = m["buildup_losses_pm"]
        own = m["own_third_losses_pm"]
        lines.append(f"**They lose it** {bl['value']:.0f} times a match in build-up (league median {bl['league']:.0f}), "
                     f"{own['value']:.0f} of them in their own third.")
        how = sorted(card["how"], key=lambda r: -r["n"])
        if how:
            top = how[0]
            worst = max(how, key=lambda r: r["chances"])
            lines.append(f"**Most often** by {HOW.get(top['lost_by'], top['lost_by'])} ({top['n']} of their "
                         f"{card['buildup_losses']} build-up losses in {card['matches']} matches). **Most costly**: {HOW.get(worst['lost_by'], worst['lost_by'])} "
                         f"({worst['chances']} became chances).")
        if res.has("team_zones"):
            z = res["team_zones"]
            z = z[(z.team == team) & (z.zx <= 2)].assign(d=lambda t: t.losses_pm - t.losses_league)
            r = z.sort_values("d", ascending=False).iloc[0]
            if r.d > 0:
                lines.append(f"**Where in their half**: {zone_name(int(r.zx), int(r.zy))} ({r.losses_pm:.1f} "
                             f"losses a match, league {r.losses_league:.1f}).")
            else:
                lines.append("**Where in their half**: no zone where they lose it more than the average team.")
        if card["who"]:
            w = card["who"][0]
            lines.append(f"**Who**: {w['loss_player_name']} ({w['loss_player_position']}) loses it most in build-up: "
                         f"{w['losses']} times, {w['pressed']} under a high press, {w['chances']} became {'a chance' if w['chances'] == 1 else 'chances'}.")
        if "back_under_pressure" in m:
            b = m["back_under_pressure"]
            lines.append(f"**Under a high press** {b['value']:.0%} of their passes go backwards (league {b['league']:.0%}; "
                         f"{ordinal(b['rank'])} of {b['of']} teams, where 1st goes back the most).")
        st.markdown("\n".join(f"- {l}" for l in lines))

        cols = st.columns(4)
        for i, (k, v) in enumerate(m.items()):
            cols[i % 4].metric(LABELS.get(k, k), fmt(k, v["value"]),
                               help=f"{ordinal(v['rank'])} highest of {v['of']} teams. League median {v['league_fmt']}.")
            cols[i % 4].caption(f"{ordinal(v['rank'])} highest of {v['of']} teams · league median {v['league_fmt']}")
        with st.expander("Who loses it in build-up"):
            st.dataframe(pd.DataFrame(card["who"]).rename(columns={
                "loss_player_name": "player", "loss_player_position": "position", "losses": "build-up losses",
                "pressed": "under a high press", "chances": "became a chance", "dispossessed": "tackled on the ball"}),
                hide_index=True, width="stretch")
        st.caption("Ranks are across 13 teams with 1 to 7 matches each, so a rank of 4 vs 6 is not a difference. "
                   "Read the extremes.")

    # ------------------------------------------------------------ C. who drives the style
    st.subheader("Who drives the style")
    if not res.has("team_drivers"):
        st.info("This section needs `team_drivers.csv`: run `python scripts/team_traits.py --results <results>`.")
    else:
        dv = res["team_drivers"]
        dv = dv[dv.team_shortname == team]
        labels = dv.drop_duplicates("trait").set_index("trait")["label"].to_dict()
        trait = st.selectbox("Trait", list(labels), format_func=labels.get, key="driver_trait")
        p = dv[dv.trait == trait].copy()
        kind, league, rate = p["kind"].iat[0], p["league_rate"].iat[0], p["team_rate"].iat[0]
        share = kind == "share"
        f = (lambda v: f"{v:.0%}") if share else (lambda v: f"{v:.1f}") if trait == "tempo" else (lambda v: f"{v:+.2f}")
        if trait == "provider":
            f = lambda v: f"{v * 1000:.1f} mG"
        p["note"] = [f"{f(r)} on {n} {'possessions' if trait in ('carry_share', 'tempo') else 'passes'}"
                     for r, n in zip(p["rate"], p["n"])]
        diff = rate - league
        movers = p.reindex(p["pull"].abs().sort_values(ascending=False).index).head(8)
        up = movers[movers["pull"] > 0].head(2)
        down = movers[movers["pull"] < 0].head(2)
        if share:
            n_all, c_all = int(p["n"].sum()), int(p["count"].sum())
            top = p.sort_values("count", ascending=False).head(2)
            lead = (f"{labels[trait].split(' (')[0]}: {team} {rate:.0%} ({c_all} of {n_all}), league {league:.0%}. "
                    f"The most by volume: " + " and ".join(f"{r.player} ({int(r['count'])})" for _, r in top.iterrows())
                    + ".")
        else:
            lead = f"{labels[trait]}: {team} {f(rate)}, league {f(league)}."
        names = lambda d: " and ".join(d["player"])
        why = []
        if len(up):
            why.append(f"{names(up)} {'push' if len(up) > 1 else 'pushes'} the team's number up")
        if len(down):
            why.append(f"{names(down)} {'pull' if len(down) > 1 else 'pulls'} it down")
        st.markdown(f"**{lead}**")
        if why:
            st.markdown("The chart isn't volume. It shows who moves the team's number away from the league, which "
                        "takes both plenty of passes *and* a rate far from the league: " + "; ".join(why) + ". "
                        "A busy player close to the league rate barely moves it, so can top the volume list and "
                        "still be missing here.")
        scale, unit = (100, "points of the team's difference from the league") if share else \
            ((1000, "mG of the team's difference from the league") if trait == "provider" else
             (1, f"contribution to the team's gap from the league ({labels[trait].split(' (')[0].lower()})"))
        st.plotly_chart(charts.drivers_bars(movers.sort_values("pull", ascending=False), unit, scale), width="stretch")
        st.caption("Each bar is how much one player moves the team's number away from the league average: their "
                   "share of the team's passes (or possessions) times how far their own rate is from the league. "
                   "The bars add up to the team's gap. Orange pushes the team above the league, blue below. "
                   "Player rates on under 30 passes are noisy.")
        with st.expander("All players"):
            p["moves"] = p["pull"] * scale
            cols = {"player": "player", "position": "position", "n": "events", "rate": "rate",
                    "share_events": "share of the team's events"}
            if share:
                p["count"] = p["count"].astype(int)
                cols["count"] = "how many"
                cols["share_count"] = "share of the team's total"
            cols["moves"] = "moves the team's number by"
            order = "count" if share else "n"
            st.dataframe(p.sort_values(order, ascending=False)[list(cols)].rename(columns=cols), hide_index=True,
                         width="stretch", column_config={
                             c: st.column_config.NumberColumn(format="percent")
                             for c in ["share of the team's events", "share of the team's total"]
                             + (["rate"] if share else [])} | {
                             "moves the team's number by": st.column_config.NumberColumn(format="%+.1f")})

    st.divider()
    tn = narrative.team_notes(ts, team, s.claims)
    st.markdown("**Style in short** " + " ".join(n.text for n in tn))
    with st.expander("Why I say this"):
        st.markdown("\n".join(f"- {n.evidence}" for n in tn))

# ------------------------------------------------------------ league style map
st.subheader("The league style map")
st.caption("0 on each axis = league average; right = more direct, up = riskier. Directness = long-pass share + forwardness. Risk = how much harder the chosen pass is than the average "
           "option, minus back-pass share. Both axes agree between odd and even matches (r 0.74 and 0.71, 10 teams in both halves), so this "
           "is the most reliable layer in the app. Colour: provider, the quality of situations a team's passes create.")
st.plotly_chart(charts.team_map(ts, highlight=None if team == ALL else team), width="stretch")

cols = [c for c in ["directness", "risk_axis", "long_share", "back_under_pressure", "provider",
                    "decision_quality", "picked_best", "creator", "progress_10s", "conceded_danger"] if c in ts]
show = ts[cols].copy()
for c in ["provider"]:
    show[c] = show[c] * 1000
PCT_COLS = [c for c in ["long_share", "back_under_pressure", "picked_best", "progress_10s", "conceded_danger"] if c in show]
show[PCT_COLS] = show[PCT_COLS] * 100
show = show.sort_values("provider", ascending=False)
show.index.name = "team"
NUM = st.column_config.NumberColumn
st.dataframe(show, width="stretch", height=36 * (len(show) + 1) + 3, column_config={
    "team": st.column_config.TextColumn("team", pinned=True),
    "directness": NUM("directness", format="%+.2f", help="Style map x axis: long-pass share + forwardness, 0 = league average."),
    "risk_axis": NUM("risk", format="%+.2f", help="Style map y axis: how much harder the chosen pass is than the average "
                                                  "option, minus back-pass share. 0 = league average."),
    "long_share": NUM("long passes", format="%.0f%%", help="Share of passes over 30 m."),
    "forwardness": NUM("forwardness", format="%+.2f", help="How much further forward the chosen pass goes than the "
                                                           "average option, standardised."),
    "back_under_pressure": NUM("back, pressed", format="%.0f%%", help="Share of passes under a high press played back."),
    "provider": NUM("provider", format="%.2f", help="mG per pass: average option value of the team's passes."),
    "decision_quality": NUM("decision quality", format="%+.3f", help="Chosen pass vs the other options, adjusted for the situation."),
    "picked_best": NUM("picked best", format="%.0f%%"),
    "creator": NUM("creator", format="%+.3f", help="Value added on the ball: possession value gained plus passing options "
                                                   "ahead gained, against possessions of the same length, position and third."),
    "progress_10s": NUM("progress 10 s", format="%.0f%%", help="How often the team progressed within 10 s of a pass: next third, box or shot."),
    "conceded_danger": NUM("counters conceded", format="%.1f%%", help="Share of the team's passes followed by a loss "
                                                                        "and an opponent box entry or shot within 10 s."),
})
