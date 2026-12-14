"""Build-Up Explorer: player profiles, team styles, and every passing decision on a pitch.

Run (after scripts/option_value.py, scripts/fingerprint.py and scripts/clips.py):
    streamlit run app/explorer.py -- --results outputs

Layout:
    lib/data.py      finds and checks the pipeline outputs, derives tables (option revaluation, execution, clips)
    lib/claims.py    what each metric may claim (rank / tiers / low confidence), from its reliability
    lib/profiles.py  percentile estimates with 80% ranges, risk quadrants
    lib/state.py     everything the pages share, built once
    lib/charts.py    figures;  lib/ui.py  Streamlit glue
    views/           one file per page
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from lib import ui  # noqa: E402

st.set_page_config(page_title="Build-Up Explorer", page_icon="⚽", layout="wide")

# Six pages in the menu. Squad, tiers and moments live inside Players and Pass replay (linked from there),
# so they are registered but not listed.
MENU = [
    ("", [("views/overview.py", "Start here", ":material/home:")]),
    ("For coaches", [("views/situations.py", "Situations", ":material/compress:"),
                     ("views/teams.py", "Team styles", ":material/scatter_plot:"),
                     ("views/players.py", "Players", ":material/person:")]),
    ("Under the hood", [("views/replay.py", "Pass replay", ":material/sports_soccer:"),
                        ("views/method.py", "How reliable is this?", ":material/verified:")]),
]
HIDDEN = [("views/squad.py", "Squad view", ":material/groups:"),
          ("views/rankings.py", "Tiers by position", ":material/leaderboard:"),
          ("views/clips.py", "Moments to watch", ":material/movie:")]
pages = [st.Page(path, title=title, icon=icon, default=(path == "views/overview.py"))
         for _, group in MENU for path, title, icon in group]
pages += [st.Page(path, title=title, icon=icon) for path, title, icon in HIDDEN]
nav = st.navigation(pages, position="hidden")
ui.sidebar(MENU)
nav.run()
