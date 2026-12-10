"""Command line: `buildup demo`, `buildup app`, `buildup report`.

    buildup demo                         synthetic data + the Build-Up Explorer, no download needed
    buildup app --results outputs        the Explorer on real pipeline outputs
    buildup report --team "Melbourne City" --results outputs --out reports/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repo root (the app lives next to src/)
APP = ROOT / "app"


def _app_lib():
    if not (APP / "lib").exists():
        sys.exit(f"Can't find the app at {APP}. Install from a clone of the repo: pip install -e '.[app]'")
    sys.path.insert(0, str(APP))


def _streamlit(results: Path, port: int) -> int:
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP / "explorer.py"), "--server.port", str(port),
           "--server.showEmailPrompt", "false",          # no first-run email prompt holding up the demo
           "--", "--results", str(results)]
    print("Opening the Build-Up Explorer:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


def show_decision(options_csv: Path) -> None:
    """Print one synthetic decision, every option valued with buildup.value.add_option_value."""
    import pandas as pd

    from .value import add_option_value

    o = pd.read_csv(options_csv)
    o = add_option_value(o.drop(columns=["V", "is_best"], errors="ignore"), completion="completion")
    size = o.groupby("decision_id")["V"].transform("size")
    missed = o[o["chosen"] & ~o["is_best"] & (size == 3)]
    if missed.empty:
        return
    pick = missed.assign(gap=missed["V_best"] - missed["V"]).nlargest(1, "gap").iloc[0]
    d = o[o["decision_id"] == pick["decision_id"]].sort_values("V", ascending=False)
    print(f"\nOne decision, every option valued (demo data, milligoals): {pick['player_in_possession_name']}, "
          f"match {pick['match_id']}, {pick['minute_start']}:{pick['second_start']:02d}")
    print("  V = c * (xThreat + P) - (1 - c) * C")
    print(f"  {'option':<22}{'c':>6}{'xThreat':>9}{'P':>7}{'C':>7}{'V':>8}")
    for _, r in d.iterrows():
        tag = " <- played" if r["chosen"] else (" <- best" if r["is_best"] else "")
        print(f"  {r['player_name']:<22}{r['completion']:>6.2f}{1000 * r['xthreat']:>9.1f}{1000 * r['P']:>7.1f}"
              f"{1000 * r['cost']:>7.1f}{1000 * r['V']:>8.2f}{tag}")


def demo(args) -> int:
    _app_lib()
    from lib import demo as d
    out = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "buildup_demo"
    d.write(out, seed=args.seed)
    print(f"Wrote synthetic demo data to {out} (invented teams and players; nothing here is real).")
    show_decision(out / "option_values.csv")
    return 0 if args.no_app else _streamlit(out, args.port)


def app(args) -> int:
    _app_lib()
    return _streamlit(Path(args.results), args.port)


def report(args) -> int:
    _app_lib()
    from lib import report as r
    paths = r.build(args.results, args.team, args.out)
    for p in paths:
        print(f"wrote {p}")
    return 0 if paths else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="buildup", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo", help="synthetic demo data and the Explorer (about a minute, no download)")
    p.add_argument("--out", help="where to write the demo data (default: a temp folder)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-app", action="store_true", help="write the data only")
    p.set_defaults(fn=demo)
    p = sub.add_parser("app", help="the Explorer on pipeline outputs")
    p.add_argument("--results", default="outputs")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(fn=app)
    p = sub.add_parser("report", help="one-page team report (PDF and PNG)")
    p.add_argument("--team", required=True, help='team name as in the data, or "all"')
    p.add_argument("--results", default="outputs")
    p.add_argument("--out", default="reports")
    p.set_defaults(fn=report)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
