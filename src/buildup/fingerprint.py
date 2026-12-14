"""Build-Up Fingerprint: style (what a player or team tends to do) and quality (how well).

Every metric carries its reliability: the split-half correlation between odd and even
matches, after removing the position-group mean, projected to the full sample with
Spearman-Brown. Quality metrics come with the probability that the player is above their
position average, from the empirical-Bayes posterior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import reliability as rel
from .turnovers import possessions
from .value import POSITION_GROUPS

NON_OPEN_PLAY = ("set_play", "disruption")
CREATED_THRESHOLD = 0.005
# Decision quality weights each decision by its stakes (best minus worst option value), capped at this
# quantile so a few huge gaps can't dominate. A near-tie (recycling between equal options) barely counts.
DQ_WEIGHT_CAP_QUANTILE = 0.9
OPTION_MEAN_COLS = ["xpass_completion", "completion", "pass_dx", "xthreat", "P", "V_cost"]


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    kind: str            # "style" or "quality"
    source: str          # "dec" (passing decisions) or "poss" (player possessions)
    column: str
    subset: str | None = None   # optional boolean column restricting the rows
    min_half: int = 15
    tiered: bool = True         # False: tiers don't hold up out of sample, show the estimate only
    weight: str | None = None   # optional weight column (weighted means, effective n)


METRICS = [
    Metric("long_share", "Long passes (>30 m)", "style", "dec", "long"),
    Metric("forwardness", "Forwardness (vs average option)", "style", "dec", "forward"),
    Metric("risk", "Risk accepted (vs average option)", "style", "dec", "risk", "has_choice"),
    Metric("back_under_pressure", "Back passes under high pressure", "style", "dec", "back", "high_pressure", 8),
    Metric("carry_share", "Carries", "style", "poss", "carry"),
    Metric("quick_release", "Quick release (<=1 s)", "style", "poss", "quick"),
    Metric("tempo", "Time on the ball (s)", "style", "poss", "duration"),
    Metric("provider", "Provider", "quality", "dec", "provided"),
    Metric("decision_quality", "Decision quality", "quality", "dec", "dq_adj", weight="dq_weight"),
    Metric("creator", "Creator", "quality", "poss", "creator"),
]


def decision_frame(o: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Open-play passing decisions with style columns measured against the decision's options."""
    if "completion" not in o:
        o = o.assign(completion=o["xpass_completion"])
        d = d.assign(completion=d["xpass_completion"])
    means = o.groupby("decision_id")[OPTION_MEAN_COLS].mean().add_suffix("_m")
    d = d.merge(means, left_on="decision_id", right_index=True)
    d = d[~d["phase"].isin(NON_OPEN_PLAY)].copy()
    d["player"] = d["player_in_possession_name"]
    # Risk as a style: how hard the chosen lane is by SkillCorner's xPass, vs the average option.
    # (The tracking-based completion is better at predicting outcomes, but as a style measure it
    # mostly picks up the moment; the xPass version is the steadier team trait: r 0.55 vs -0.09.)
    d["risk"] = d["xpass_completion_m"] - d["xpass_completion"]     # + = riskier than the average option
    d["forward"] = d["pass_dx"] - d["pass_dx_m"]
    d["cost_taken"] = d["V_cost"] - d["V_cost_m"]
    d["back"] = (d["pass_dx"] < -2).astype(float)
    d["long"] = (d["pass_len"] > 30).astype(float)
    d["high_pressure"] = d["passer_pressure_id"] >= 4
    # A decision with one option says nothing about risk appetite (risk is 0 by construction);
    # leaving those out lifts player reliability from 0.23 to 0.33.
    d["has_choice"] = d["n_options"] >= 2
    d["provided"] = d["V_progression"]
    # Decision quality relative to what's typical for the same position, phase and option count,
    # each decision weighted by its stakes (see DQ_WEIGHT_CAP_QUANTILE). Unweighted, a near-tie counted
    # as much as a big choice; weighting lifts within-position reliability from 0.39 to 0.47.
    stakes = (d["V_best"] - d["V_worst"]).where(d["decision_quality"].notna())   # one-option decisions: no choice
    d["dq_weight"] = stakes.clip(upper=stakes.quantile(DQ_WEIGHT_CAP_QUANTILE))
    keys = ["pos_group", "phase", "n_options"]
    w = d["dq_weight"].fillna(0)
    num = (d["decision_quality"].fillna(0) * w).groupby([d[k] for k in keys]).transform("sum")
    den = w.groupby([d[k] for k in keys]).transform("sum")
    d["dq_adj"] = d["decision_quality"] - (num / den.replace(0, np.nan))
    return d


def possession_frame(events: pd.DataFrame, ovc: pd.DataFrame) -> pd.DataFrame:
    """Open-play player possessions with carry, tempo and option-creation columns."""
    p = possessions(events)
    p = p[~p["team_in_possession_phase_type"].isin(NON_OPEN_PLAY)].copy()
    p = p.merge(ovc[["match_id", "poss_event_id", "best_ev_start", "best_ev_pass", "on_ball_value_created"]],
                left_on=["match_id", "event_id"], right_on=["match_id", "poss_event_id"], how="left")
    p["player"] = p["player_name"]
    p["pos_group"] = p["player_position"].map(POSITION_GROUPS).fillna("Other")
    p["carry"] = (p["carry"] == True).astype(float)  # noqa: E712
    p["quick"] = (p["duration"] <= 1.0).astype(float)
    p["created"] = (p["on_ball_value_created"] >= CREATED_THRESHOLD).astype(float)
    # Creator: what the player adds while they have the ball, from two SkillCorner fields that
    # are each measured at the start and end of the possession:
    #   epv_gain       = possession EPV gained on the ball (possession_epv_delta_for)
    #   opt_ahead_gain = passing options ahead at the end minus at the start
    # Each is compared with possessions of the same length, position and pitch third, so
    # holding the ball longer or playing higher up doesn't count as creating. Possessions
    # ending in a shot are left out (the shot dominates the EPV change).
    ok = p["end_type"] != "shot"
    p["epv_gain"] = p["possession_epv_delta_for"].where(ok)
    p["opt_ahead_gain"] = p["n_passing_options_ahead_at_end"] - p["n_passing_options_ahead_at_start"]
    p["duration_band"] = pd.cut(p["duration"], [-1, 0.5, 1, 2, 3, 5, np.inf], labels=False)
    z = []
    for c in ["epv_gain", "opt_ahead_gain"]:
        adj = p[c] - p[ok].groupby(["duration_band", "pos_group", "third_start"], observed=True)[c].transform("mean")
        z.append(adj / adj.std())
    p["creator"] = (z[0] + z[1]).where(ok)
    return p


def _rows(m: Metric, dec: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    df = dec if m.source == "dec" else poss
    df = df[df[m.subset]] if m.subset else df
    df = df[df[m.column].notna()]
    return df[df[m.weight] > 0] if m.weight else df


def split_half(df: pd.DataFrame, col: str, by: str, match_rank: dict, min_half: int,
               within: str | None = "pos_group", weight: str | None = None) -> dict:
    """Odd-vs-even-match correlation of per-`by` means (optionally within position). See buildup.reliability."""
    sh = rel.split_half(df, col, entity=by, occasion="match_id", group=within, min_per_half=min_half,
                        occasion_rank=match_rank, weight=weight)
    return {"split_half_r": sh.r, "full_sample_reliability": sh.reliability, "n": sh.n_entities}


def reliability_table(dec: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    match_rank = {m: i for i, m in enumerate(sorted(dec["match_id"].unique()))}
    rows = []
    for m in METRICS:
        df = _rows(m, dec, poss)
        raw = split_half(df, m.column, "player", match_rank, m.min_half, within=None, weight=m.weight)
        wp = split_half(df, m.column, "player", match_rank, m.min_half, weight=m.weight)
        team = split_half(df, m.column, "team_shortname", match_rank, 1, within=None, weight=m.weight)
        rows.append({"metric": m.key, "label": m.label, "kind": m.kind,
                     "player_r_raw": raw["split_half_r"], "player_r_within_position": wp["split_half_r"],
                     "player_reliability": wp["full_sample_reliability"], "players": wp["n"],
                     "team_r": team["split_half_r"]})
    return pd.DataFrame(rows)


def posterior(df: pd.DataFrame, value: str, by: str = "player", group: str = "pos_group",
              min_half: int = 15, weight: str | None = None) -> pd.DataFrame:
    """Empirical-Bayes estimate per player, shrunk to their position mean, calibrated on split halves.

    Thin wrapper over buildup.reliability.shrink (method described there), keeping the column names
    the pipeline uses: n, dev, grp, group_mean, mean, se2, B, shrunk, sd, p_above_position.
    """
    s = rel.shrink(df, value, entity=by, occasion="match_id", group=group, min_per_half=min_half, weight=weight)
    out = pd.DataFrame({"n": s["n"], "dev": s["raw"] - s["group_mean"], "grp": s["group"], "group_mean": s["group_mean"],
                        "mean": s["raw"], "se2": s.attrs["sigma2"] / s.get("n_eff", s["n"]), "B": s["B"], "shrunk": s["estimate"],
                        "sd": s["sd"], "p_above_position": s["p_above"]})
    out.attrs.update(tau2=s.attrs["tau2"], sigma2=s.attrs["sigma2"], players_in_calibration=s.attrs["entities_in_calibration"])
    return out


def tier(p: float) -> str:
    return rel.tier(p)


def player_fingerprint(dec: pd.DataFrame, poss: pd.DataFrame, min_decisions: int = 40,
                       min_possessions: int = 40) -> pd.DataFrame:
    """One row per player: style percentiles within position and quality estimates with tiers."""
    n_dec = dec.groupby("player").size()
    n_pos = poss.groupby("player").size()
    keep = n_dec[n_dec >= min_decisions].index.intersection(n_pos[n_pos >= min_possessions].index)
    pos = dec.groupby("player")["pos_group"].agg(lambda s: s.mode().iloc[0])
    team = dec.groupby("player")["team_shortname"].agg(lambda s: s.mode().iloc[0])
    fp = pd.DataFrame({"team": team, "pos_group": pos, "n_decisions": n_dec, "n_possessions": n_pos}).loc[keep]
    for m in METRICS:
        rows = _rows(m, dec, poss)
        rows = rows.assign(pos_group=rows["player"].map(pos).fillna(rows["pos_group"]))
        s = posterior(rows, m.column, min_half=m.min_half, weight=m.weight)
        fp[m.key] = s["shrunk"].reindex(fp.index)
        if m.kind == "quality" and m.tiered:
            fp[m.key + "_p_above"] = s["p_above_position"].reindex(fp.index).round(3)
            fp[m.key + "_tier"] = fp[m.key + "_p_above"].map(lambda p: tier(p) if pd.notna(p) else np.nan)
    for m in METRICS:
        fp[m.key + "_pct"] = fp.groupby("pos_group")[m.key].rank(pct=True).round(2)
    return fp[fp["pos_group"].isin(["CB", "FB", "MF", "AM", "FW"])]


def validate_tiers(dec: pd.DataFrame, poss: pd.DataFrame, min_actions: int = 20) -> dict:
    """Out-of-sample check of the quality tiers: estimate on odd matches, look at even matches.

    For each tier from the odd-match posterior: how many players, and the share whose
    even-match mean is above their position mean.
    """
    out = {}
    for m in [m for m in METRICS if m.kind == "quality"]:
        rows = _rows(m, dec, poss)
        rank = {mid: i for i, mid in enumerate(sorted(rows["match_id"].unique()))}
        half = rows["match_id"].map(rank) % 2
        a, b = rows[half == 1], rows[half == 0]
        s = posterior(a, m.column, min_half=max(m.min_half // 2, 5), weight=m.weight)
        s = s[s["n"] >= min_actions]
        bd = _other_half(b, m, min_actions)
        j = s.join(bd, how="inner", rsuffix="_b")
        j["tier"] = j["p_above_position"].map(tier)
        out[m.key] = {t: {"players": int(len(g)), "share_above_in_other_half": round(float((g["mean_b"] > 0).mean()), 2)}
                      for t, g in j.groupby("tier")}
    return out


def _other_half(b: pd.DataFrame, m: Metric, min_actions: int) -> pd.DataFrame:
    """Per-player deviation from the position mean in the held-out half (weighted if the metric is)."""
    gm = rel._group_mean(b, "pos_group", m.column, m.weight)
    b = b.assign(_dev=b[m.column] - b["pos_group"].map(gm))
    bd = rel._wmean(b, "player", "_dev", m.weight)
    n = b.groupby("player").size()
    bd = bd.assign(size=n.reindex(bd.index))
    return bd[bd["size"] >= min_actions][["mean", "size"]]


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def team_style(dec: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    """Team build-up style on two axes plus outcomes.

    directness = mean z of long-pass share and forwardness
    risk       = mean z of risk accepted and (minus) back-pass share
    Only components that are stable at team level between odd and even matches are used
    (long 0.49, forwardness 0.54, risk 0.55, back-pass share 0.69; time on the ball 0.06,
    turnover cost accepted -0.2 and back passes under high pressure 0.12 are not).
    """
    t = dec.groupby("team_shortname").agg(
        decisions=("decision_id", "size"), long_share=("long", "mean"), forwardness=("forward", "mean"),
        risk=("risk", "mean"), cost_taken=("cost_taken", "mean"), provider=("provided", "mean"),
        decision_quality=("dq_adj", "mean"), picked_best=("picked_best", "mean"),
        progress_10s=("outcome_prog_10s", "mean"), conceded_danger=("outcome_conceded_danger", "mean"))
    dq = dec[dec["dq_adj"].notna() & (dec["dq_weight"] > 0)]
    t["decision_quality"] = rel._wmean(dq, "team_shortname", "dq_adj", "dq_weight")["mean"]   # weighted by stakes
    hp = dec[dec["high_pressure"]]
    t["back_under_pressure"] = hp.groupby("team_shortname")["back"].mean()
    t["back_share"] = dec.groupby("team_shortname")["back"].mean()
    pt = poss.groupby("team_shortname").agg(tempo=("duration", "mean"), carry_share=("carry", "mean"),
                                            creator=("creator", "mean"), on_ball_gain=("epv_gain", "mean"))
    t = t.join(pt)
    t["directness"] = (_z(t["long_share"]) + _z(t["forwardness"])) / 2
    t["risk_axis"] = (_z(t["risk"]) - _z(t["back_share"])) / 2
    return t


def team_outcomes(data_dir, events: pd.DataFrame, turnovers: pd.DataFrame) -> pd.DataFrame:
    """Per-match averages of what each team scored and allowed, over its matches in the data.

    goals from match.json; shots from possessions ending in a shot; dangerous counters are
    open-play turnovers that became a box entry or shot within 10 s (`dangerous_10s`).
    """
    from .io import load_match_meta

    rows = []
    for mid in events["match_id"].unique():
        m = load_match_meta(data_dir, mid)
        h, a = m["home_team"]["short_name"], m["away_team"]["short_name"]
        rows += [{"match_id": mid, "team_shortname": h, "goals_for": m["home_team_score"], "goals_against": m["away_team_score"]},
                 {"match_id": mid, "team_shortname": a, "goals_for": m["away_team_score"], "goals_against": m["home_team_score"]}]
    g = pd.DataFrame(rows)
    p = possessions(events)
    shots = p[p["end_type"] == "shot"].groupby(["match_id", "team_shortname"]).size().rename("shots_for")
    g = g.merge(shots.reset_index(), on=["match_id", "team_shortname"], how="left").fillna({"shots_for": 0})
    opp = g[["match_id", "team_shortname", "shots_for"]].rename(columns={"team_shortname": "opp", "shots_for": "shots_against"})
    g = g.merge(g[["match_id", "team_shortname"]].rename(columns={"team_shortname": "opp"}), on="match_id")
    g = g[g["opp"] != g["team_shortname"]].merge(opp, on=["match_id", "opp"]).drop(columns="opp")
    lost = turnovers.groupby(["match_id", "losing_team_id"]).agg(counters_conceded=("dangerous_10s", "sum"),
                                                                  turnovers=("dangerous_10s", "size")).reset_index()
    ids = p.groupby(["match_id", "team_id"])["team_shortname"].first().reset_index()
    lost = lost.merge(ids, left_on=["match_id", "losing_team_id"], right_on=["match_id", "team_id"])
    g = g.merge(lost[["match_id", "team_shortname", "counters_conceded", "turnovers"]], on=["match_id", "team_shortname"], how="left")
    out = g.groupby("team_shortname").agg(matches=("match_id", "nunique"), goals_for=("goals_for", "mean"),
                                          goals_against=("goals_against", "mean"), shots_for=("shots_for", "mean"),
                                          shots_against=("shots_against", "mean"),
                                          counters_conceded=("counters_conceded", "mean"), turnovers=("turnovers", "mean"))
    out["goal_diff"] = out["goals_for"] - out["goals_against"]
    return out
