"""Who drives each team trait, and how each trait varies match to match.

Usage:
    python scripts/team_traits.py --results outputs

Reads decisions_style.parquet and possessions_style.parquet (written by fingerprint.py). Writes:

  team_drivers.csv   per team, trait and player: events, the player's rate, their share of the team's events,
                     their share of the team's count (for count traits such as long passes), and their "pull":
                     share of events x (player rate - league rate). A team's pulls add up exactly to
                     team rate - league rate, so pull says how much of the team's difference from the league
                     each player accounts for.
  team_matches.csv   per team, match and trait: the team's value in that match, the opponent, and
                     the number of events behind it. Not shown in the app (1-7 matches per team is too few to
                     separate habits from one-off games); kept for the "future work" slide.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# trait: (source, column, subset column or None, label, kind)  kind "share" = a 0/1 rate, "mean" = a measure
TRAITS = {
    "long_share": ("dec", "long", None, "Long passes (>30 m)", "share"),
    "forwardness": ("dec", "forward", None, "Forwardness (vs average option)", "mean"),
    "risk": ("dec", "risk", "has_choice", "Risk accepted (vs average option)", "mean"),
    "back_share": ("dec", "back", None, "Back passes", "share"),
    "back_under_pressure": ("dec", "back", "high_pressure", "Back passes under a high press", "share"),
    "carry_share": ("poss", "carry", None, "Carries (moved 2 m+ with the ball)", "share"),
    "tempo": ("poss", "duration", None, "Time on the ball (s)", "mean"),
    "provider": ("dec", "provided", None, "Provider (mG a pass)", "mean"),
    "decision_quality": ("dec", "dq_adj", None, "Decision quality", "mean"),
    "progress_10s": ("dec", "outcome_prog_10s", None, "Progressed a third within 10 s", "share"),
}
MIN_PLAYER = 10
# Traits whose rows carry a weight (decision quality: each decision weighted by its stakes).
WEIGHTS = {"decision_quality": "dq_weight"}


def frames(R: Path) -> dict[str, pd.DataFrame]:
    dec = pd.read_parquet(R / "decisions_style.parquet")
    poss = pd.read_parquet(R / "possessions_style.parquet")
    dec = dec.assign(position=dec.get("player_in_possession_position"))
    poss = poss.assign(position=poss.get("player_position"))
    return {"dec": dec, "poss": poss}


def _rows(src: dict[str, pd.DataFrame], trait: str) -> pd.DataFrame:
    s, col, sub, _, _ = TRAITS[trait]
    df = src[s]
    if sub is not None and sub in df:
        df = df[df[sub].astype(bool)]
    df = df[df[col].notna()]
    w = df[WEIGHTS[trait]] if trait in WEIGHTS and WEIGHTS[trait] in df else 1.0
    df = df.assign(val=df[col].astype(float), w=w)
    df = df[df["w"] > 0]
    return df.assign(wv=df["val"] * df["w"])[["team_shortname", "match_id", "player", "position", "val", "w", "wv"]]



def drivers(src: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = []
    for trait, (_, _, _, label, kind) in TRAITS.items():
        r = _rows(src, trait)
        league = r["wv"].sum() / r["w"].sum()
        tg = r.groupby("team_shortname")
        team = pd.DataFrame({"team_rate": tg["wv"].sum() / tg["w"].sum(), "team_n": tg.size(), "team_sum": tg["val"].sum()})
        pg = r.groupby(["team_shortname", "player"])
        p = (pg.agg(position=("position", lambda s: s.mode().iat[0] if s.notna().any() else ""),
                    n=("val", "size"), count=("val", "sum"))
             .assign(rate=pg["wv"].sum() / pg["w"].sum())[["position", "n", "rate", "count"]]
             .reset_index().join(team, on="team_shortname"))
        p["share_events"] = p["n"] / p["team_n"]
        p["share_count"] = p["count"] / p["team_sum"] if kind == "share" else float("nan")
        p["pull"] = p["share_events"] * (p["rate"] - league)
        p["league_rate"] = league
        p["trait"], p["label"], p["kind"] = trait, label, kind
        out.append(p)
    d = pd.concat(out, ignore_index=True)
    return d.drop(columns=["team_sum"])


def per_match(src: dict[str, pd.DataFrame]) -> pd.DataFrame:
    dec = src["dec"]
    teams = dec.groupby("match_id")["team_shortname"].unique()
    opp = {(m, t): next((u for u in ts if u != t), "") for m, ts in teams.items() for t in ts}
    out = []
    for trait, (_, _, _, label, kind) in TRAITS.items():
        r = _rows(src, trait)
        gg = r.groupby(["team_shortname", "match_id"])
        g = pd.DataFrame({"value": gg["wv"].sum() / gg["w"].sum(), "n": gg.size()}).reset_index()
        g["trait"], g["label"], g["kind"] = trait, label, kind
        out.append(g)
    m = pd.concat(out, ignore_index=True)
    m["opponent"] = [opp.get((a, b), "") for a, b in zip(m["match_id"], m["team_shortname"])]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs")
    R = Path(ap.parse_args().results)
    src = frames(R)
    drivers(src).to_csv(R / "team_drivers.csv", index=False)
    per_match(src).to_csv(R / "team_matches.csv", index=False)
    print("wrote team_drivers.csv and team_matches.csv to", R)


if __name__ == "__main__":
    main()
