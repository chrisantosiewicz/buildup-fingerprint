"""Streamlit glue shared by the pages: loading once, the data-status panel, and claim badges."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import streamlit as st

from . import data, state
from .claims import Claim

BADGE = {"rank": ":blue-badge[Ranked]", "tier": ":violet-badge[Tiers]", "low": ":gray-badge[Low confidence]"}


def results_dir() -> str:
    """--results if given; otherwise the bundled app_data/ (the hosted app), falling back to outputs/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    args, _ = ap.parse_known_args(sys.argv[1:])
    if args.results:
        return args.results
    bundle = Path(__file__).resolve().parents[2] / "app_data"
    return str(bundle) if bundle.exists() else "outputs"


@st.cache_resource(show_spinner="Loading results…")
def _load(path: str) -> state.AppState:
    return state.build(data.load_results(path))


def app() -> state.AppState:
    return _load(st.session_state.get("results_dir", results_dir()))


def need(*keys: str) -> None:
    """Stop the page with a clear message when a file it needs was not produced."""
    s = app()
    missing = [k for k in keys if not s.res.has(k)]
    if missing:
        names = {src.key: src.names[-1] for src in data.SOURCES}
        st.info("This page needs " + ", ".join(f"`{names[k]}`" for k in missing) + " in the results folder. "
                "Run the pipeline (see README) or point the app at another folder in the sidebar.")
        st.stop()


def badge(c: Claim | None) -> str:
    if not c:
        return ""
    return BADGE[c.level] + (" :orange-badge[Indicative]" if c.note.startswith("Indicative") else "")


def mg(x: float, signed: bool = False) -> str:
    return f"{x * 1000:+.2f} mG" if signed else f"{x * 1000:.2f} mG"


GLOSSARY = {
    "Option value": "What a pass is worth before it's played: chance it arrives × (threat + what the receiver can do "
                    "next) − chance it's cut out × what losing it there costs.",
    "mG (milli-goals)": "Thousandths of a goal. 10 mG = a 1% chance of a goal; most passes are worth a few mG.",
    "Best option": "The value model's best option: the pass with the highest option value among those on at that moment.",
    "Progress": "The team reaches the next third, gets into the box or shoots within 10 s.",
    "Counter": "A box entry or shot by the opponent within 10 s of winning the ball.",
    "High press": "SkillCorner's pressure on the passer at level 4 or 5 of 5.",
    "Provider": "Average option value of a player's passes: how good the situations they hand on are.",
    "Creator": "Value added on the ball before passing: threat and options gained while carrying or holding it.",
    "Decision quality": "How the chosen pass compares with the other options, adjusted for the situation.",
    "Tiers": "Above / around / below the position average, used when a number isn't precise enough to rank.",
    "Reliability": "How well a player's number from odd matches predicts it in even matches (0 = noise, 1 = exact).",
    "κ (kappa)": "On the pass replay: how much you fear losing the ball. 1 = neutral, 3 = very cautious.",
}


def glossary() -> None:
    st.markdown("\n".join(f"- **{k}**: {v}" for k, v in GLOSSARY.items()))


def sidebar(menu: list | None = None) -> None:
    s = app()
    if menu:
        with st.sidebar:
            for header, group in menu:
                if header:
                    st.caption(header)
                for path, title, icon in group:
                    st.page_link(path, label=title, icon=icon)
            st.divider()
    if s.res.demo:
        st.warning("**Demo mode: synthetic data.** Teams, players and numbers are invented so you can try the app "
                   "without the 2 GB download. Point the app at real pipeline outputs for real results.", icon="🧪")
    with st.sidebar:
        st.caption("SkillCorner open data · A-League 2024/25 · 20 matches")
        with st.expander("Glossary"):
            glossary()
        with st.expander("Data status", expanded=bool(s.res.issues)):
            st.text_input("Results folder", key="results_dir", value=results_dir(),
                          help="Folder with the pipeline outputs (searched one level deep).")
            for k, p in s.res.paths.items():
                st.markdown(f"✓ `{p.name}`")
            for issue in s.res.issues:
                st.markdown(f"✗ {issue}")


def link(where, page: str, label: str, icon: str | None = None) -> None:
    """st.page_link that degrades to plain text when the page isn't registered (a page rendered on its own,
    as in the tests)."""
    try:
        where.page_link(page, label=label, icon=icon)
    except Exception:  # StreamlitPageNotFoundError outside the full app
        where.markdown(f"→ {label}")
