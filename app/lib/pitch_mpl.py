"""Static pitch figures with mplsoccer: one passing decision, every option valued (for the README, reports, video).

Coordinates are SkillCorner's: metres from the centre spot, attacking left to right. If a tracking frame is
passed (columns x, y, team where team is "attack" or "defense"), every player on the pitch is drawn too.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

BLUE, ORANGE, AQUA, MUTED, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#1f1f1c"
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("v", [ORANGE, "#f1f0ea", BLUE])


def _num(v, default):
    return default if v is None or pd.isna(v) else float(v)


def surname(name: str) -> str:
    return name.split(". ", 1)[-1] if isinstance(name, str) and ". " in name else str(name)


def _screen_above(ax, a, b) -> bool:
    """Is point a above point b on screen (whatever the axis direction)?"""
    return ax.transData.transform(a)[1] >= ax.transData.transform(b)[1]


def draw_decision(d: pd.DataFrame, ax=None, frame: pd.DataFrame | None = None, labels: bool = True,
                  label_size: float = 9):
    """Draw one decision (its option rows) on a pitch. Returns (fig, ax)."""
    r0 = d.iloc[0]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=_num(r0.get("pitch_length"), 105),
                  pitch_width=_num(r0.get("pitch_width"), 68), pitch_color="#f3f6ef", line_color="#b9b8b2",
                  linewidth=1.2, goal_type="box")
    if ax is None:
        fig, ax = pitch.draw(figsize=(9, 6))
    else:
        fig = ax.figure
        pitch.draw(ax=ax)
    if frame is not None and len(frame):
        for side, color in [("attack", "#9bbfe9"), ("defense", "#f3b69b")]:
            f = frame[frame["team"] == side]
            pitch.scatter(f["x"], f["y"], ax=ax, s=60, color=color, edgecolors="white", linewidth=0.8, zorder=2)
    vmax = max(float(d["V"].abs().max()), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for r in d.itertuples():
        pitch.lines(r.passer_x, r.passer_y, r.opt_x, r.opt_y, ax=ax, lw=3.2 if r.chosen else 1.6,
                    color=ORANGE if r.chosen else "#c9c8c2", linestyle="-" if r.chosen else "--",
                    zorder=3 if r.chosen else 2, comet=False)
        pitch.scatter(r.opt_x, r.opt_y, ax=ax, s=320, color=CMAP(norm(r.V)), zorder=4,
                      edgecolors=AQUA if r.is_best else "white", linewidth=3.5 if r.is_best else 1.5)
        if labels:
            tag = " (chosen)" if r.chosen else ""
            best = "  best" if r.is_best else ""
            up = _screen_above(ax, (r.opt_x, r.opt_y), (r0.passer_x, r0.passer_y))
            ax.annotate(f"{surname(r.player_name)}{tag}\n{r.V * 1000:+.1f} mG{best}", (r.opt_x, r.opt_y),
                        xytext=(0, 13 if up else -13), textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=label_size, color=INK, zorder=5,
                        fontweight="bold" if (r.chosen or r.is_best) else "normal")
    pitch.scatter(r0.passer_x, r0.passer_y, ax=ax, s=260, marker="D", color=BLUE, edgecolors="white", zorder=5)
    if labels:
        ch = d[d["chosen"]]
        target = (ch["opt_x"].iloc[0], ch["opt_y"].iloc[0]) if len(ch) else (r0.passer_x, r0.passer_y - 1)
        up = not _screen_above(ax, target, (r0.passer_x, r0.passer_y))   # away from the chosen pass
        ax.annotate(surname(r0.player_in_possession_name), (r0.passer_x, r0.passer_y), xytext=(0, 16 if up else -16),
                    textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=label_size,
                    color=BLUE, zorder=5, fontweight="bold")
    return fig, ax


def value_bars(d: pd.DataFrame, ax) -> None:
    """Each option's value split into threat, the receiver's next options, and turnover cost (milli-goals)."""
    d = d.sort_values("V")
    y = np.arange(len(d))
    names = [surname(n) + (" *" if c else "") for n, c in zip(d["player_name"], d["chosen"])]
    ax.barh(y, d["V_reward"] * 1000, color="#7fb0e8", label="threat")
    ax.barh(y, d["V_progression"] * 1000, left=d["V_reward"] * 1000, color=BLUE, label="receiver's next options")
    ax.barh(y, -d["V_cost"] * 1000, color=ORANGE, label="turnover cost")
    ax.scatter(d["V"] * 1000, y, color=INK, marker="D", s=28, zorder=3, label="option value")
    ax.set_yticks(y, names)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("milli-goals  (* = chosen)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, frameon=False)


def hero(d: pd.DataFrame, title: str, subtitle: str = "", frame: pd.DataFrame | None = None):
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.2)
    ax = fig.add_subplot(gs[0])
    draw_decision(d, ax=ax, frame=frame, label_size=10)
    bx = fig.add_subplot(gs[1])
    value_bars(d, bx)
    fig.suptitle(title, x=0.06, ha="left", fontsize=15, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.06, 0.905, subtitle, ha="left", fontsize=10.5, color=MUTED)
    fig.text(0.06, 0.03, "Option value = completion × (threat + receiver's next options) − (1 − completion) × turnover "
             "cost, in goals. Ring = best option. Attacking left to right.", fontsize=8.5, color=MUTED)
    return fig


def png_bytes(fig, dpi: int = 160) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()
