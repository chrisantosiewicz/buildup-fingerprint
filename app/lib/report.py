"""One-page team report (A4, PDF + PNG) for a club analyst: style, costliest build-up losses, best and missed options.

    buildup report --team "Melbourne City" --results outputs --out reports
    buildup report --team all --results outputs --out reports
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, narrative, pitch_mpl, state  # noqa: E402
from .pitch_mpl import BLUE, INK, MUTED, ORANGE, surname  # noqa: E402


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _text_block(ax, title: str, lines: list[str], width: int = 95, size: float = 9, step: float = 0.075):
    ax.axis("off")
    ax.text(0, 1, title, fontsize=11, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
    y = 1 - 2.2 * step
    for ln in lines:
        wrapped = textwrap.fill(ln, width)
        ax.text(0, y, wrapped, fontsize=size, color=INK, va="top", transform=ax.transAxes)
        y -= step * (wrapped.count("\n") + 1.6)


def _style_map(ax, ts: pd.DataFrame, team: str):
    others = ts.drop(index=team)
    ax.scatter(others["directness"], others["risk_axis"], s=40, color="#c9c8c2")
    for t, r in others.iterrows():
        ax.annotate(t.replace(" (demo)", ""), (r["directness"], r["risk_axis"]), fontsize=6.5, color=MUTED,
                    xytext=(0, 5), textcoords="offset points", ha="center")
    r = ts.loc[team]
    ax.scatter([r["directness"]], [r["risk_axis"]], s=140, color=ORANGE, edgecolors="white", linewidths=1.5, zorder=3)
    ax.annotate(team, (r["directness"], r["risk_axis"]), fontsize=9, fontweight="bold", color=INK,
                xytext=(0, 8), textcoords="offset points", ha="center")
    ax.axhline(0, color=MUTED, lw=0.6), ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("← patient · directness · direct →", fontsize=8)
    ax.set_ylabel("← safe · risk accepted · risky →", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Where the team sits: build-up style", fontsize=10, loc="left", color=INK)


def _key_numbers(res: data.Results, team: str) -> list[str]:
    ts = res["team_style"]
    n = len(ts)
    out = []

    def rank(col, high_is_good=True):
        rk = ts[col].rank(ascending=not high_is_good).astype(int)[team]
        return f"{rk} of {n}"
    r = ts.loc[team]
    if "picked_best" in ts:
        out.append(f"Picked the best passing option {r['picked_best']:.0%} of the time ({rank('picked_best')}).")
    if "progress_10s" in ts:
        out.append(f"Build-up reached progress within 10 s {r['progress_10s']:.0%} of the time ({rank('progress_10s')}).")
    if "conceded_danger" in ts:
        out.append(f"Dangerous counters conceded per decision: {r['conceded_danger']:.1%} "
                   f"({rank('conceded_danger', high_is_good=False)}, 1 = fewest).")
    return out


def _turnover_summary(root: Path, team: str) -> str | None:
    p = data.find(root, "team_buildup_turnovers.csv")
    if p is None:
        return None
    t = pd.read_csv(p)
    if "losing_team" not in t or team not in set(t["losing_team"]):
        return None
    r = t.set_index("losing_team").loc[team]
    goals = f", {int(r['goals'])} goals" if "goals" in r and pd.notna(r["goals"]) else ""
    return f"Build-up turnovers: {int(r['bu_turnovers'])}, of which {int(r['danger'])} became dangerous counters{goals}."


def _decisions(opts: pd.DataFrame, team: str) -> pd.DataFrame:
    o = opts[opts["team_shortname"] == team]
    d = data.decision_index(o)
    g = o.groupby("decision_id")["V"]
    d["V_best"] = g.max().reindex(d["decision_id"]).to_numpy()
    d["V_mean"] = g.mean().reindex(d["decision_id"]).to_numpy()
    d["n_opt"] = g.size().reindex(d["decision_id"]).to_numpy()
    return d


def build_one(res: data.Results, st: state.AppState, team: str, out: Path) -> list[Path]:
    ts = res["team_style"]
    fig = plt.figure(figsize=(8.27, 11.69))          # A4 portrait
    gs = fig.add_gridspec(5, 2, height_ratios=[0.55, 1.6, 1.05, 1.75, 0.25], hspace=0.45, wspace=0.25,
                          left=0.07, right=0.95, top=0.925, bottom=0.04)
    fig.text(0.07, 0.975, f"{team}: build-up report", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.07, 0.952, "SkillCorner open data · A-League 2024/25 · 20 matches · values in milli-goals (mG)"
             + ("   ·   SYNTHETIC DEMO DATA" if res.demo else ""), fontsize=8, color=ORANGE if res.demo else MUTED,
             va="top")
    head = fig.add_subplot(gs[0, :])
    notes = narrative.team_notes(ts, team, st.claims)
    _text_block(head, "In short", [" ".join(n.text for n in notes)], width=110, size=9.5, step=0.22)

    _style_map(fig.add_subplot(gs[1, 0]), ts, team)
    lines = _key_numbers(res, team)
    tsum = _turnover_summary(res.root, team)
    if tsum:
        lines.append(tsum)
    _text_block(fig.add_subplot(gs[1, 1]), "Key numbers", lines, width=48, size=8.5)

    loss_ax = fig.add_subplot(gs[2, :])
    loss_ax.axis("off")
    loss_ax.set_title("Costliest build-up losses: passes cut out where a counter was most likely to hurt",
                      fontsize=10, loc="left", color=INK)
    best_ax, miss_ax = fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1])
    if res.has("options"):
        d = _decisions(res["options"], team)
        lost = d[~d["received"]].copy()
        o = res["options"]
        lost["cost_mG"] = lost["cost"] * 1000
        top = lost.nlargest(5, "cost_mG")
        rows = [[str(r.match_id), f"P{r.period} {r.clock}", f"{surname(r.player_in_possession_name)} → {surname(r.player_name)}",
                 f"{r.completion:.0%}", f"{r.cost_mG:.1f}"] for r in top.itertuples()]
        if rows:
            tb = loss_ax.table(cellText=rows, colLabels=["match", "time", "pass", "completion chance", "cost if lost (mG)"],
                               loc="upper left", colLoc="left", cellLoc="left", bbox=[0, 0, 1, 0.85])
            tb.auto_set_font_size(False), tb.set_fontsize(8)
            for (i, _), c in tb.get_celld().items():
                c.set_edgecolor("#e4e3de")
                if i == 0:
                    c.set_text_props(fontweight="bold", color=MUTED)
        multi = d[d["n_opt"] >= 3]
        best = multi.loc[(multi["V"] - multi["V_mean"]).idxmax()] if len(multi) else None
        miss = multi.loc[(multi["V"] - multi["V_best"]).idxmin()] if len(multi) else None
        for ax, r, title in [(best_ax, best, "Best decision: most value above the average option"),
                             (miss_ax, miss, "Missed option: biggest gap to the best option")]:
            if r is None:
                ax.axis("off")
                continue
            pitch_mpl.draw_decision(o[o["decision_id"] == r["decision_id"]], ax=ax, label_size=6.5)
            ax.set_title(f"{title}\nmatch {r['match_id']} · P{r['period']} {r['clock']}", fontsize=8.5, loc="left", color=INK)
    else:
        p = data.find(res.root, "player_buildup_turnovers.csv")
        pt = pd.read_csv(p) if p else pd.DataFrame()
        pt = pt[pt["team"] == team].sort_values(["danger", "lost"], ascending=False).head(5) if len(pt) else pt
        if len(pt):
            loss_ax.set_title("Who loses it in build-up, and how often it turns into a dangerous counter",
                              fontsize=10, loc="left", color=INK)
            rows = [[r.player_name, r.pos, f"{int(r.poss)}", f"{int(r.lost)}", f"{int(r.danger)}", f"{r.lost_per100:.1f}"]
                    for r in pt.itertuples()]
            tb = loss_ax.table(cellText=rows, colLabels=["player", "pos", "possessions", "lost",
                                                         "dangerous counters", "lost per 100"],
                               loc="upper left", colLoc="left", cellLoc="left", bbox=[0, 0, 1, 0.85])
            tb.auto_set_font_size(False), tb.set_fontsize(8)
            for (i, _), c in tb.get_celld().items():
                c.set_edgecolor("#e4e3de")
                if i == 0:
                    c.set_text_props(fontweight="bold", color=MUTED)
        else:
            loss_ax.text(0, 0.7, "Needs option_values.csv from the pipeline.", fontsize=9, color=MUTED,
                         transform=loss_ax.transAxes)
        clips = res["clips"] if res.has("clips") else pd.DataFrame()
        tc = clips[clips["team"] == team] if len(clips) else clips
        _text_block(best_ax, "Moments to show", [f"{r.player}, match {r.match_id} P{r.period} {r.clock}: {r.what}"
                                                 for r in tc.head(6).itertuples()] or ["No clips for this team."], width=48, size=7.5, step=0.06)
        _text_block(miss_ax, "Best and missed options", ["Pitch views of the team's best decision and biggest missed "
                                                          "option appear here once option_values.csv is in the results."],
                    width=48, size=7.5, step=0.06)

    foot = fig.add_subplot(gs[4, :])
    foot.axis("off")
    foot.text(0, 0.5, "Team style axes agree between odd and even matches (r 0.74 and 0.71, 10 teams). Player-level quality is "
              "reported in tiers only; see the Build-Up Explorer for ranges.", fontsize=7, color=MUTED,
              transform=foot.transAxes, va="center")
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"report_{_slug(team)}"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=130, facecolor="white")
    plt.close(fig)
    return [base.with_suffix(".pdf"), base.with_suffix(".png")]


def build(results: str | Path, team: str, out: str | Path) -> list[Path]:
    res = data.load_results(results)
    if not res.has("team_style"):
        raise SystemExit(f"team_style.csv not found under {results}")
    st = state.build(res)
    ts = res["team_style"]
    teams = list(ts.index) if team.lower() == "all" else [team]
    missing = [t for t in teams if t not in ts.index]
    if missing:
        raise SystemExit(f"Unknown team {missing}. Teams: {', '.join(ts.index)}")
    paths = []
    for t in teams:
        paths += build_one(res, st, t, Path(out))
    return paths
