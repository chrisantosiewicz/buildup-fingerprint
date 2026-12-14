"""The hero decision: one real passing decision, every option valued, as a README figure and a 12 s video clip.

Usage (real data, on the machine with the pipeline outputs and the SkillCorner open data):
    python scripts/hero_figure.py --results outputs --data ../opendata/data
Demo (synthetic, to check the layout):
    python scripts/hero_figure.py --demo

Writes figures/hero_decision.png, video/hero_replay.mp4 and figures/hero_decision.json (which decision, so the
README figure and the video always show the same one).

The hero is pinned to HERO_DECISION, the play the README, video and deck use, so a rerun after a model refresh
can't swap it. Pass --decision ID to show another one, or --auto for the automatic choice below.

Automatic choice (--auto): a build-up decision under high pressure with exactly three options, where the player did not
pick the best one and the best one changes with risk appetite, taking the largest gap to the best option.
The video is 1920×1080, 30 fps, 12 s: passer and options, then each option's value about 2.5 s apart, then the
chosen option against the best one. The bottom 270 px stay empty for captions.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from lib import data, demo, pitch_mpl  # noqa: E402
from lib.pitch_mpl import AQUA, BLUE, INK, MUTED, ORANGE, surname  # noqa: E402

PRESSURE = {1: "no", 2: "low", 3: "medium", 4: "high", 5: "very high"}


# Sydney FC, 63:10: King under a high press, three options. Pinned 2026-11-21: since the 2026-11-06 model
# refresh the automatic choice is a different play (1953632_8_894, Central Coast, 86:21).
HERO_DECISION = "2013725_8_622"


def pick_decision(opts: pd.DataFrame) -> str:
    n = opts.groupby("decision_id")["V"].transform("size")
    o = opts[n == 3]
    if "phase" in o:
        o = o[o["phase"].isin(["build_up", "create"])] if o["phase"].isin(["build_up", "create"]).any() else o
    if "passer_pressure_id" in o:
        hp = o[o["passer_pressure_id"] >= 4]
        o = hp if len(hp) else o
    flips = set(data.flip_decisions(o))
    g = o.groupby("decision_id")
    gap = g["V"].max() - o[o["chosen"]].set_index("decision_id")["V"]
    missed = gap[(gap > 0) & gap.index.isin(flips)]
    if not len(missed):
        missed = gap[gap > 0]
    return missed.idxmax()  # ids look like "match_event_option"; int() would read the underscores as digit separators


def tracking_frame(data_dir: str | None, d: pd.DataFrame) -> pd.DataFrame | None:
    """All players at the pass frame, attacking team towards +x (needs pass_frame, team_id, period columns)."""
    r = d.iloc[0]
    if not data_dir or not {"pass_frame", "team_id", "period"} <= set(d.columns):
        return None
    from buildup.tracking import MatchTracking
    snap = MatchTracking(data_dir, int(r["match_id"])).snapshot(int(r["pass_frame"]), int(r["team_id"]), int(r["period"]))
    if snap is None:
        return None
    return pd.DataFrame({"x": snap["x_rel"], "y": snap["y_rel"],
                         "team": np.where(snap["team"] == "own", "attack", "defense")})


def describe(d: pd.DataFrame) -> tuple[str, str]:
    ch = d[d["chosen"]].iloc[0]
    best = d.loc[d["V"].idxmax()]
    press = PRESSURE.get(int(ch.get("passer_pressure_id", 0) or 0), "")
    title = f"{surname(ch['player_in_possession_name'])} under {press} pressure: which pass is worth most?"
    sub = (f"{ch['team_shortname']} · match {ch['match_id']} · {int(ch['minute_start'])}:{int(ch['second_start']):02d}"
           f" · chose {surname(ch['player_name'])} ({ch['V'] * 1000:+.1f} mG), best was "
           f"{surname(best['player_name'])} ({best['V'] * 1000:+.1f} mG)")
    return title, sub


def video(d: pd.DataFrame, path: Path, frame: pd.DataFrame | None = None, fps: int = 30, seconds: float = 12.0) -> None:
    W, H, CAP = 1920, 1080, 270
    dpi = 120
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="white")
    # Pitch in the top 810 px; the caption band at the bottom stays empty.
    ax = fig.add_axes([0.04, CAP / H + 0.01, 0.92, 0.82 - CAP / H - 0.01])   # pitch between captions and title
    r0 = d.iloc[0]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=float(r0.get("pitch_length", 105) or 105),
                  pitch_width=float(r0.get("pitch_width", 68) or 68), pitch_color="#f3f6ef",
                  line_color="#b9b8b2", linewidth=1.4, goal_type="box")
    pitch.draw(ax=ax)
    title, _ = describe(d)
    fig.text(0.04, 0.955, title, fontsize=22, fontweight="bold", color=INK, va="top")
    if frame is not None and len(frame):
        for side, color in [("attack", "#9bbfe9"), ("defense", "#f3b69b")]:
            f = frame[frame["team"] == side]
            pitch.scatter(f["x"], f["y"], ax=ax, s=110, color=color, edgecolors="white", linewidth=1, zorder=2)
    d = d.sort_values("V").reset_index(drop=True)          # reveal from worst to best
    vmax = max(float(d["V"].abs().max()), 1e-6)
    norm = plt.Normalize(-vmax, vmax)
    lines, dots, labels = [], [], []
    for r in d.itertuples():
        (ln,) = ax.plot([r.passer_x, r.opt_x], [r.passer_y, r.opt_y], ls="--", lw=2, color="#c9c8c2", zorder=3)
        dot = ax.scatter([r.opt_x], [r.opt_y], s=650, color="#dcdbd5", edgecolors="white", linewidths=2, zorder=4)
        up = pitch_mpl._screen_above(ax, (r.opt_x, r.opt_y), (r0.passer_x, r0.passer_y))
        ax.annotate(surname(r.player_name), (r.opt_x, r.opt_y), xytext=(0, 20 if up else -20),
                    textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=15, color=INK, zorder=5)
        val = ax.annotate(f"{r.V * 1000:+.1f} mG", (r.opt_x, r.opt_y), xytext=(0, 42 if up else -42),
                          textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=17,
                          fontweight="bold", color=BLUE if r.V > 0.0005 else ORANGE if r.V < -0.0005 else INK,
                          alpha=0, zorder=5)
        lines.append(ln), dots.append(dot), labels.append(val)
    ax.scatter([r0.passer_x], [r0.passer_y], s=520, marker="D", color=BLUE, edgecolors="white", zorder=6)
    ch0 = d[d["chosen"]].iloc[0]
    up = not pitch_mpl._screen_above(ax, (ch0["opt_x"], ch0["opt_y"]), (r0.passer_x, r0.passer_y))
    ax.annotate(surname(r0.player_in_possession_name), (r0.passer_x, r0.passer_y), xytext=(0, 22 if up else -22),
                textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=15, color=BLUE,
                fontweight="bold", zorder=6)
    verdict = fig.text(0.04, 0.89, "", fontsize=17, color=MUTED, va="top")
    ch_i = int(d.index[d["chosen"]][0])
    best_i = int(d["V"].idxmax())
    reveal = [2.5 + 2.5 * i for i in range(len(d))]          # 2.5, 5.0, 7.5 s
    final = reveal[-1] + 2.5                                   # 10 s

    def update(k):
        t = k / fps
        for i, at in enumerate(reveal):
            a = float(np.clip((t - at) / 0.4, 0, 1))
            labels[i].set_alpha(a)
            if a > 0:
                dots[i].set_facecolor(pitch_mpl.CMAP(norm(d.at[i, "V"])))
        if t >= final:
            lines[ch_i].set(color=ORANGE, ls="-", lw=4.5)
            dots[best_i].set_edgecolor(AQUA), dots[best_i].set_linewidth(6)
            ch, best = d.loc[ch_i], d.loc[best_i]
            verdict.set_text(f"Chosen: {surname(ch['player_name'])} ({ch['V'] * 1000:+.1f} mG)   ·   "
                             f"Best: {surname(best['player_name'])} ({best['V'] * 1000:+.1f} mG)")
            verdict.set_color(INK)
        return labels + dots + lines + [verdict]

    anim = animation.FuncAnimation(fig, update, frames=int(seconds * fps), blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]),
              dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs")
    ap.add_argument("--data", help="SkillCorner open data folder, to draw every player from tracking")
    ap.add_argument("--decision", help=f"decision_id (default: the pinned hero, {HERO_DECISION})")
    ap.add_argument("--auto", action="store_true", help="pick the decision automatically instead of the pinned hero")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data (layout check only)")
    ap.add_argument("--figures", default=str(ROOT / "figures"))
    ap.add_argument("--video", default=str(ROOT / "video"), help="not committed (video/ is in .gitignore)")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    if args.demo:
        src = demo.write(Path(tempfile.gettempdir()) / "buildup_demo")
        opts = data.load_results(src)["options"]
        suffix = "_demo"
    else:
        p = data.find(Path(args.results), "option_values.csv") or data.find(Path(args.results), "option_values.parquet")
        if p is None:
            sys.exit("option_values.csv not found: run scripts/option_value.py first (or use --demo)")
        opts = data._tidy_options(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False))
        suffix = ""
    if args.decision is not None:
        did = args.decision
    elif args.auto or args.demo:
        did = pick_decision(opts)
    else:
        did = HERO_DECISION
    if not (opts["decision_id"].astype(str) == str(did)).any():
        sys.exit(f"decision {did} is not in the option table (use --auto, or --decision with another id)")
    d = opts[opts["decision_id"].astype(str) == str(did)]
    frame = None if args.demo else tracking_frame(args.data, d)
    title, sub = describe(d)
    figs, vids = Path(args.figures), Path(args.video)
    figs.mkdir(parents=True, exist_ok=True)
    png = figs / f"hero_decision{suffix}.png"
    png.write_bytes(pitch_mpl.png_bytes(pitch_mpl.hero(d, title, sub, frame=frame), dpi=200))
    (figs / f"hero_decision{suffix}.json").write_text(json.dumps({
        "decision_id": str(did), "match_id": int(d["match_id"].iloc[0]), "title": title, "subtitle": sub,
        "tracking": frame is not None, "synthetic": bool(args.demo)}, indent=2))
    print(f"wrote {png}")
    if not args.no_video:
        mp4 = vids / f"hero_replay{suffix}.mp4"
        video(d, mp4, frame)
        print(f"wrote {mp4}")


if __name__ == "__main__":
    main()
