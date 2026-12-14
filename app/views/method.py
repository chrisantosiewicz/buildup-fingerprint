"""How reliable is this? The claim each metric supports, and the checks behind the model."""

import pandas as pd
import streamlit as st

from lib import charts, ui
from lib.claims import RANK_MIN, TIER_MIN

ui.need("reliability")
s = ui.app()
st.title("How reliable is this?")
st.markdown(
    f"Each metric is computed on odd and even matches separately. **Reliability** is how well the two halves agree "
    f"after removing the position average, projected to all 20 matches. At {RANK_MIN} or above the app ranks players; "
    f"from {TIER_MIN} to {RANK_MIN} it shows tiers and ranges; below {TIER_MIN} it shows a wide range with a low "
    "confidence label and makes the claim at team level and with moments to watch. In short: **style** (how a "
    "player passes) is clear after a few games, **quality** (how well) needs many more.")
st.plotly_chart(charts.reliability_chart(s.claims), width="stretch")

GAMES_NOW = 3  # the typical player's games in our 20 matches


def games_for(target: float, rel: float) -> float:
    """Spearman-Brown: games per player needed to reach `target` reliability."""
    return GAMES_NOW * target * (1 - rel) / (rel * (1 - target))


# execution (low confidence, reliability ~0.1) is left out: it is read at team level, not projected per player
rels = [c.reliability for c in s.claims.values() if c.reliability > 0 and c.level != "low"]
if rels:
    st.info(f"**With more data, firmer conclusions.** My 20 matches give the typical player about {GAMES_NOW} games. "
            f"Projecting each measure's reliability, every style and quality measure (execution aside) becomes rankable (0.5) at about "
            f"{max(games_for(0.5, r) for r in rels):.0f} games and precise (0.8) at about "
            f"{max(games_for(0.8, r) for r in rels):.0f}, so one full season of tracking data would make playstyle "
            "conclusions firm player by player.")
KIND = {"style": "how a player passes", "quality": "how well"}
st.dataframe(pd.DataFrame([{"measure": c.label, "type": KIND.get(c.kind, c.kind),
                            "player reliability": c.reliability,
                            "team: odd vs even matches (r)": f"{c.team_r:.2f}" if c.team_r is not None and c.team_r == c.team_r else "–",
                            "what the app claims": "Not reliable per player: team level only"
                            if c.level == "low" else c.text}
                           for c in s.claims.values()]),
             hide_index=True, width="stretch", height=36 * (len(s.claims) + 1) + 3, column_config={
                 "player reliability": st.column_config.NumberColumn(format="%.2f"),
                 "team: odd vs even matches (r)": st.column_config.TextColumn(
                     help="Correlation between each team's number in its odd and its even matches "
                                         "(13 teams, so read only big gaps)."),
})
st.caption("Execution is measured inside the app from the option table, with the same odd/even check.")

st.subheader("The value model, part by part")
st.markdown("value = c × (T + γ · P) − (1 − c) × κ · C. Every part is trained and scored on matches it never saw.\n\n"
            "- **c, will it arrive:** SkillCorner's xPass plus the space around each option from tracking, 0.3 s "
            "before the pass. Checked below.\n"
            "- **T, threat:** SkillCorner's xThreat at the receiver's spot.\n"
            "- **P, the receiver's next options:** a gradient-boosted model of the best option the receiver will have "
            "next. It explains about half the variation (R² 0.51, against 0.30 for xThreat alone). Refit to correct "
            "for which passes get played, the option rankings barely move (rank correlation 0.998).\n"
            "- **C, cost if it's cut out:** a model of whether a lost ball becomes a box entry or shot within 10 s, "
            "from 2,752 turnovers (AUC 0.80), times how often those counters become goals.\n"
            "- **γ and κ:** coach dials, both 1. See the γ check at the bottom of this page.")

st.subheader("Does option value predict what happens?")
st.markdown("AUC below is how well a number ranks passes that led to progress within 10 s above those that didn't: "
            "0.5 is a coin flip, 1 is perfect. Football outcomes are noisy, so modest values are normal; what "
            "matters is that the full option value beats each of its parts on their own.")
val = s.res.summary("buildup", "validation")
if val:
    NAMES = {"V": "Option value (the value model)", "progression_only": "Receiver's next options only",
             "xThreat_only": "Threat at the target only (xThreat)", "completion_only": "Chance it arrives only",
             "xPass_only": "SkillCorner xPass only"}
    auc = val.get("progress_10s_auc", {})
    t = pd.DataFrame([{"predictor": NAMES.get(k, k), "AUC for progress in 10 s": v} for k, v in auc.items()])
    st.dataframe(t.sort_values("AUC for progress in 10 s", ascending=False), hide_index=True, width="stretch",
                 column_config={"AUC for progress in 10 s": st.column_config.ProgressColumn(
                     min_value=0.4, max_value=0.7, format="%.3f")})
    q = val.get("progress_rate_by_V_quintile")
    if q:
        st.markdown("**Progress rate by fifth of option value**, lowest to highest: "
                    + " → ".join(f"{v:.0%}" for v in q.values()) + ".")
ev = s.res.summaries.get("evidence", {})
ss = ev.get("same_situation", {})
if ss:
    g, ci = ss["within_stratum_gap_outcome_prog_10s"], ss["within_stratum_gap_outcome_prog_10s_95ci"]
    orr = ss.get("conditional_logit_picked_best", {}).get("outcome_conceded_danger", {})
    st.markdown(f"**Same situation, different choice.** Comparing decisions in the same phase, third, pressure, "
                f"number of options and score ({ss['strata']} groups, {ss['decisions']:,} decisions), playing the "
                f"best option led to progress {g * 100:.1f} percentage points more often (95% interval {ci[0] * 100:.1f} to "
                f"{ci[1] * 100:.1f})"
                + (f", and the odds of conceding a counter were {orr['odds_ratio']:.2f} times as high "
                   f"({orr['95ci'][0]:.2f} to {orr['95ci'][1]:.2f})." if orr else "."))
comp = s.res.summary("buildup", "completion_model", "auc")
cal = ev.get("calibration", {}).get("tracking_model", {})
if comp:
    st.markdown(f"**Will the pass arrive?** My tracking-based completion model ranks completed above failed passes "
                f"with AUC {comp.get('with_tracking'):.3f} on matches it never saw, against "
                f"{comp.get('skillcorner_xpass'):.3f} for SkillCorner's own xPass"
                + (f", and its probabilities are calibrated: on average within "
                   f"{cal['expected_calibration_error'] * 100:.1f} percentage points of what happened." if cal else "."))
gs = s.res.summary("buildup", "gamma_sensitivity")
if gs:
    st.markdown("**How much should the receiver's next pass count (γ)?** Counting it more predicts progress "
                "slightly better but danger worse; the app uses γ = 1, and player rankings barely move between "
                "0.5 and 2.")
    g = pd.DataFrame(gs).rename(columns={"gamma": "γ", "progress_10s_auc": "predicts progress (AUC)",
                                         "conceded_danger_auc": "predicts danger (AUC)",
                                         "share_picked_best": "players picked the best option"})
    g["players picked the best option"] = g["players picked the best option"] * 100
    st.dataframe(g, hide_index=True, column_config={
        "players picked the best option": st.column_config.NumberColumn(format="%.0f%%")})
