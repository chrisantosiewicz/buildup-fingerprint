"""Figure 2 of the README: does picking the model's best option pay off, and does it hold at other dial settings?

Left: progress within 10 s by fifths of the value of the pass played.
Right: the like-for-like test (evidence.same_situation) re-run with the best option re-picked at each
setting of the coach dials γ (how much the next pass counts) and κ (how much we fear the counter).
Writes dials.json to --results and fig2_does_it_work.png to --out.

Usage:
    python scripts/dials.py --results outputs --out figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence as ev

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, LIGHT, ORANGE = "#2a78d6", "#a9cbf1", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})

# (label, γ, κ)
SETTINGS = [("Neutral", 1, 1), ("Cautious: fear the counter ×2", 1, 2), ("Chasing: next pass ×2", 2, 1),
            ("Aggressive", 2, 0.5), ("Protecting a lead", 0.5, 2)]


def dials(o: pd.DataFrame, dec0: pd.DataFrame, n_boot: int = 500) -> list[dict]:
    """Re-pick the best option at each dial setting and re-run the like-for-like test."""
    ev.N_BOOT = n_boot
    o = o.copy()
    o["chosen"] = o["chosen"].astype(bool)
    o["Vprog1"] = o["completion"] * o["P"]          # V = V_reward + γ·c·P − κ·V_cost
    multi = dec0.loc[dec0["n_options"] >= 2, "decision_id"]
    base_best, out = None, []
    for label, g, k in SETTINGS:
        V = o["V_reward"] + g * o["Vprog1"] - k * o["V_cost"]
        best = V == V.groupby(o["decision_id"]).transform("max")
        pb = pd.Series(best[o["chosen"]].values, index=o.loc[o["chosen"], "decision_id"].values)
        pb = pb[~pb.index.duplicated()]
        best_opt = (o.loc[best, ["decision_id"]].assign(i=o.index[best])
                    .drop_duplicates("decision_id").set_index("decision_id")["i"])
        if base_best is None:
            base_best = best_opt
        dec = dec0.copy()
        dec["picked_best"] = dec["decision_id"].map(pb).fillna(False).astype(bool)
        r = ev.same_situation(dec)
        danger = r["conditional_logit_picked_best"]["outcome_conceded_danger"]
        out.append({
            "setting": label, "gamma": g, "kappa": k,
            "best_option_changes_vs_neutral": round(float((best_opt.reindex(multi) != base_best.reindex(multi)).mean()), 3),
            "progress_gap": r["within_stratum_gap_outcome_prog_10s"],
            "progress_gap_95ci": r["within_stratum_gap_outcome_prog_10s_95ci"],
            "counter_odds_ratio": danger["odds_ratio"], "counter_odds_ratio_95ci": danger["95ci"],
        })
        print(label, json.dumps(out[-1]))
    return out


def fifths(o: pd.DataFrame, dec: pd.DataFrame) -> list[float]:
    """Progress within 10 s by fifths of the value of the option played."""
    chosen = o[o["chosen"].astype(bool)].drop_duplicates("decision_id")[["decision_id", "V"]]
    d = dec[["decision_id", "outcome_prog_10s"]].merge(chosen, on="decision_id")
    q = pd.qcut(d["V"].rank(method="first"), 5, labels=False)
    return [round(float(x), 3) for x in d.groupby(q)["outcome_prog_10s"].mean()]


def figure(prog: list[float], rows: list[dict], n_decisions: int, path: Path) -> None:
    fig = plt.figure(figsize=(12, 4.6))
    ax = fig.add_axes((0.05, 0.16, 0.3, 0.66))
    bars = ax.bar(range(5), [p * 100 for p in prog], color=[LIGHT] * 4 + [BLUE], width=0.65)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%",
                ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(range(5), ["Lowest", "2nd", "3rd", "4th", "Highest"])
    ax.set_xlabel("Value of the pass played (fifths)")
    ax.set_ylim(0, 75)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", visible=False)
    ax.set_title("Team moved up a third within 10 s", loc="left", fontsize=11)

    tx = fig.add_axes((0.40, 0.1, 0.59, 0.72))
    tx.axis("off")
    cols = ["Coach's setting", "γ", "κ", "Best pass\nchanges", "Progress when\nbest was picked", "Odds of conceding\na counter"]
    cell = [[r["setting"], f"{r['gamma']:g}", f"{r['kappa']:g}",
             "—" if r["gamma"] == r["kappa"] == 1 else f"{r['best_option_changes_vs_neutral']:.0%}",
             f"+{r['progress_gap'] * 100:.1f} pts ({r['progress_gap_95ci'][0] * 100:.1f}–{r['progress_gap_95ci'][1] * 100:.1f})",
             f"{(r['counter_odds_ratio'] - 1):+.0%} ({(r['counter_odds_ratio_95ci'][1] - 1):+.0%} to {(r['counter_odds_ratio_95ci'][0] - 1):+.0%})"]
            for r in rows]
    t = tx.table(cellText=cell, colLabels=cols, loc="upper center", cellLoc="center",
                 colWidths=[0.30, 0.06, 0.06, 0.13, 0.22, 0.23])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 2.1)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID)
        if i == 0:
            c.set_text_props(color=INK2, fontweight="bold")
            c.set_facecolor("#f1f0ec")
            c.set_height(c.get_height() * 1.35)
        elif i == 1:
            c.set_facecolor("#eaf2fc")
        if j == 0 and i > 0:
            c.set_text_props(ha="left")
            c.PAD = 0.04
    tx.set_title("Same test at other dial settings (like-for-like, 95% CI)", loc="left", fontsize=11)
    fig.suptitle("Picking the model's best option pays off, whatever the coach's dials", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, f"Left: all {n_decisions:,} decisions. Right: {rows[0].get('decisions', 12086):,} decisions with 2+ options, "
             "compared within the same phase, third, pressure, options and game state. "
             "Counter = box entry or shot within 10 s. A-League 2024/25, 20 matches.",
             fontsize=7.5, color=MUTED)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--boot", type=int, default=500, help="match bootstraps for the progress CI")
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(R / "option_values.csv", low_memory=False,
                    usecols=["decision_id", "chosen", "P", "completion", "V", "V_reward", "V_cost"])
    dec = pd.read_parquet(R / "decisions_style.parquet")
    rows = dials(o, dec, a.boot)
    for r in rows:
        r["decisions"] = int((dec["n_options"] >= 2).sum())
    prog = fifths(o, dec)
    (R / "dials.json").write_text(json.dumps({"progress_by_value_fifth": prog, "settings": rows}, indent=1))
    figure(prog, rows, len(dec), out / "fig2_does_it_work.png")
    print("wrote", R / "dials.json", "and", out / "fig2_does_it_work.png")


if __name__ == "__main__":
    main()
