"""Scouting notes: two or three plain sentences per player or team, built only from what the data supports.

Rules that keep the narrative honest:
- a metric speaks only if its claim level is tier or rank (never "low");
- a sentence needs a clear lean: chance above the position average >= 0.68 or <= 0.32;
  0.68 to 0.8 is hedged ("tends to"), beyond 0.8 is stated plainly;
- one sentence per family (tempo and quick release say the same thing), strongest first, three at most;
- indicative claims say so in the sentence.

New measures plug in by adding a template under their metric name: when the pipeline writes the metric's
percentile and reliability, the sentence starts appearing; until then it is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

LEAN, CLEAR = 0.68, 0.8

# metric: (family, (high: 3rd person, base form), (low: 3rd person, base form))
TEMPLATES = {
    # Written by scripts/extra_traits.py (skipped if it hasn't been run).
    "tempo_buildup": ("tempo", ("is patient on the ball in build-up", "be patient on the ball in build-up"),
                      ("moves the ball on quickly in build-up", "move the ball on quickly in build-up")),
    "run_behind_share": ("runs", ("makes a lot of runs in behind", "run in behind"),
                         ("rarely runs in behind", "come short rather than run in behind")),
    "run_short_share": ("runs", ("often comes short to receive", "come short to receive"),
                        ("rarely comes short to receive", "stay high rather than come short")),
    "run_wide_share": ("runs", ("often runs wide to stretch play", "run wide to stretch play"),
                       ("rarely runs wide", "stay inside rather than run wide")),
    # Written by scripts/fingerprint.py.
    "back_under_pressure": ("pressure", ("goes back to recycle when pressed hard", "go back to recycle when pressed hard"),
                            ("keeps looking forward even under heavy pressure", "keep looking forward even under heavy pressure")),
    "tempo": ("tempo", ("takes time on the ball before releasing it", "take time on the ball before releasing it"),
              ("moves the ball on quickly", "move the ball on quickly")),
    "quick_release": ("tempo", ("often plays first time", "play first time"),
                      ("rarely plays first time", "settle the ball before passing")),
    "forwardness": ("direction", ("picks forward options more than most", "pick forward options more than most"),
                    ("chooses the safer sideways or backward option", "choose the safer sideways or backward option")),
    "risk": ("risk", ("tries the harder passes", "try the harder passes"),
             ("picks the easier passing lane", "pick the easier passing lane")),
    "long_share": ("length", ("goes long often", "go long often"), ("keeps passes short", "keep passes short")),
    "carry_share": ("carry", ("carries the ball to open up the next pass", "carry the ball to open up the next pass"),
                    ("prefers to pass rather than carry", "prefer to pass rather than carry")),
    "provider": ("provider", ("leaves receivers with good options", "leave receivers with good options"),
                 ("often hands the ball to a teammate with little on", "hand the ball to a teammate with little on")),
    "decision_quality": ("decision", ("usually picks the best option on", "pick the best option on"),
                         ("often misses a better option", "miss a better option")),
    "execution": ("execution", ("completes more passes than the situation suggests",
                                "complete more passes than the situation suggests"),
                  ("completes fewer passes than expected", "complete fewer passes than expected")),
    "creator": ("creator", ("adds value on the ball before passing", "add value on the ball before passing"),
                ("rarely improves the picture on the ball", "rarely improve the picture on the ball")),
}


@dataclass(frozen=True)
class Note:
    text: str
    metric: str
    strength: float      # |chance above average − 0.5|
    evidence: str


def pct(x: float) -> str:
    """0.2 -> '20th'"""
    n = int(round(x * 100))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def surname(name: str) -> str:
    return name.split(". ", 1)[-1] if ". " in name else name


def player_notes(profile: pd.DataFrame, claims: dict, name: str, limit: int = 3) -> list[Note]:
    """profile: one player's rows from AppState.profile (indexed by metric). Notes are verb phrases; see sentence()."""
    cands = []
    for metric, (family, high, low) in TEMPLATES.items():
        c = claims.get(metric)
        if c is None or c.level == "low" or metric not in profile.index:
            continue
        p = profile.at[metric, "p_above"]
        if pd.isna(p) or LEAN > p > 1 - LEAN:
            continue
        third, base = high if p >= 0.5 else low
        text = third if max(p, 1 - p) >= CLEAR else f"tends to {base}"
        if c.note.startswith("Indicative"):
            text += " (indicative)"
        row = profile.loc[metric]
        side, q = ("above", p) if p >= 0.5 else ("below", 1 - p)
        ev = (f"{c.label}: {q:.0%} likely {side} the average player in this position. Best guess: "
              f"{pct(row['estimate'])} percentile (80% likely between the {pct(row['lo'])} and {pct(row['hi'])})")
        cands.append((family, Note(text, metric, abs(p - 0.5), ev)))
    seen, out = set(), []
    for family, n in sorted(cands, key=lambda x: -x[1].strength):
        if family not in seen:
            seen.add(family)
            out.append(n)
    return out[:limit]


def sentence(name: str, notes: list[Note]) -> str:
    """'Kikianis takes time on the ball, carries it to open up the next pass, and adds value on the ball.'"""
    if not notes:
        return ""
    parts = [n.text for n in notes]
    body = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]
    return f"{surname(name)} {body}."


NO_OPTION_MIN = 30


def no_option_line(row: pd.Series | None) -> str:
    """A plain count, never a tier: the no-option measure fails the odd/even check, so it describes, not ranks."""
    if row is None or pd.isna(row.get("n")) or row["n"] < NO_OPTION_MIN:
        return ""
    return (f"With no forward option on ({int(row['n'])} touches), {surname(row.name)} recycled within 1.5 s "
            f"{row['quick_recycle']:.0%} of the time, made a new option {row['made_option']:.0%} of the time and lost the ball "
            f"{row['lost']:.0%} of the time (median {row['median_s']:.1f} s on the ball). A description, not a ranking.")


TEAM_STYLE = {(True, True): "direct and brave", (True, False): "direct but careful",
              (False, True): "patient but willing to force passes", (False, False): "patient and safe"}
TEAM_TRAITS = {  # column: (needs team reliability from this metric, high phrase, low phrase)
    "carry_share": ("carry_share", "carry the ball more than most", "carry the ball less than most"),
    "long_share": ("long_share", "go long more than most", "rarely go long"),
    "provider": ("provider", "leave receivers with better options than most", "often leave receivers with little on"),
    "creator": ("creator", "add the most value on the ball", "add the least value on the ball"),
    "progress_10s": (None, "turn build-up into progress more often than most", "struggle to turn build-up into progress"),
    "conceded_danger": (None, "concede more dangerous counters from build-up", "rarely concede counters from build-up"),
}
TEAM_TRAIT_LABEL = {"carry_share": "Carries", "long_share": "Long-pass share", "provider": "Provider (mG a pass)",
                    "creator": "Creator", "progress_10s": "Build-up reaching the next third within 10 s",
                    "conceded_danger": "Dangerous counters conceded from build-up"}


def team_notes(ts: pd.DataFrame, team: str, claims: dict, limit: int = 3, edge: int = 3) -> list[Note]:
    """Style from the two axes (the most reliable layer), then the team's clearest standouts (top or bottom `edge`)."""
    if team not in ts.index:
        return []
    r = ts.loc[team]
    out = [Note(f"{team} build up in a way that is {TEAM_STYLE[(r['directness'] >= 0, r['risk_axis'] >= 0)]}.",
                "style", 1.0, f"Directness {r['directness']:+.2f} and risk accepted {r['risk_axis']:+.2f} on the league style map "
                f"(0 = league average; positive = more direct, riskier)")]
    cands = []
    for col, (rel_metric, high, low) in TEAM_TRAITS.items():
        if col not in ts.columns or pd.isna(r[col]):
            continue
        if rel_metric and (claims.get(rel_metric) is None or (claims[rel_metric].team_r or 0) < 0.4):
            continue  # not a stable team trait
        rank = int(ts[col].rank(ascending=False)[team])
        n = len(ts)
        if rank <= edge or rank > n - edge:
            text = high if rank <= edge else low
            cands.append(Note(f"They {text}.", col, abs(rank - (n + 1) / 2), f"{TEAM_TRAIT_LABEL.get(col, col)}: {_ord(rank)} highest of {n} teams"))
    out += sorted(cands, key=lambda x: -x.strength)
    return out[:limit]
