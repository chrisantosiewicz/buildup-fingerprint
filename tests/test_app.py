import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).parent))

from app_fixtures import write  # noqa: E402
from lib import claims, data, profiles, state  # noqa: E402


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return write(tmp_path_factory.mktemp("results"))


def test_missing_files_are_issues_not_crashes(tmp_path):
    write(tmp_path, options=False)
    (tmp_path / "clips.csv").unlink()
    res = data.load_results(tmp_path)
    assert res.has("players") and not res.has("options") and not res.has("clips")
    assert any("option_values" in i for i in res.issues) and any("clips.csv" in i for i in res.issues)
    s = state.build(res)
    assert "execution" not in s.claims and len(s.profiles)


def test_results_found_one_level_down(tmp_path, results):
    sub = tmp_path / "fingerprint"
    sub.mkdir()
    (sub / "player_fingerprint.csv").write_bytes((results / "player_fingerprint.csv").read_bytes())
    assert data.find(tmp_path, "player_fingerprint.csv") == sub / "player_fingerprint.csv"


def test_revalue_matches_pipeline_at_default_weights(results):
    o = data.load_results(results)["options"]
    r = data.revalue(o, 1.0, 1.0)
    assert np.allclose(r["V"], o["V"]) and (r["is_best"] == o["is_best"]).all()
    no_fear = data.revalue(o, 1.0, 0.0)
    assert (no_fear["V"] >= o["V"] - 1e-12).all()


def test_claim_levels_follow_thresholds():
    assert [claims.level(x) for x in (0.55, 0.5, 0.32, 0.29, np.nan)] == ["rank", "rank", "tier", "low", "low"]


def test_overrides_only_lower_levels():
    rel = pd.DataFrame({"metric": ["provider", "creator"], "label": ["Provider", "Creator"], "kind": "quality",
                        "player_reliability": [0.9, 0.1]})
    c = claims.claims(rel)
    assert c["provider"].level == "tier" and c["creator"].level == "low" and c["creator"].note


def test_estimates_respect_reliability_and_sample_size():
    sure = profiles.estimate(0.9, 0.95, 100, 100)
    noisy = profiles.estimate(0.9, 0.2, 100, 100)
    few = profiles.estimate(0.9, 0.55, 40, 100)
    many = profiles.estimate(0.9, 0.55, 250, 100)
    assert abs(sure.estimate - 0.9) < abs(noisy.estimate - 0.9)
    assert 0.5 < noisy.estimate < sure.estimate
    assert (noisy.hi - noisy.lo) > (sure.hi - sure.lo)
    assert (few.hi - few.lo) > (many.hi - many.lo)
    assert sure.lo <= sure.estimate <= sure.hi


def test_ranges_widen_as_reliability_falls():
    # Less reliable metric -> wider range, all the way down (it used to narrow again below 0.5).
    widths = [profiles.estimate(0.9, r).hi - profiles.estimate(0.9, r).lo for r in (0.95, 0.8, 0.5, 0.3, 0.1, 0.02)]
    assert all(a < b for a, b in zip(widths, widths[1:]))
    assert profiles.estimate(0.9, 0.02).hi - profiles.estimate(0.9, 0.02).lo > 0.7


def test_state_builds_profiles_and_execution(results):
    s = state.build(data.load_results(results))
    assert "execution" in s.claims
    assert set(s.profiles["metric"]) >= {"provider", "decision_quality", "execution", "forwardness", "risk"}
    assert s.profiles[["estimate", "lo", "hi"]].dropna().pipe(lambda d: ((d.lo <= d.estimate) & (d.estimate <= d.hi)).all())


def test_clips_link_to_decisions(results):
    res = data.load_results(results)
    c = data.link_clips(res["clips"], res["options"])
    missed = c[c["kind"] == "missed_option"]
    assert missed["decision_id"].notna().all()
    orphan = pd.DataFrame([{"kind": "creator", "match_id": 99, "period": 1, "clock": "1:00", "player": "Nobody"}])
    assert data.link_clips(orphan, res["options"])["decision_id"].isna().all()


@pytest.mark.skipif(not os.environ.get("BUILDUP_RESULTS"), reason="set BUILDUP_RESULTS to the real results folder")
def test_real_results_keep_the_agreed_claims():
    """Provider, decision quality, creator and risk are all tiers. A model change that moves these should be a decision."""
    c = claims.claims(data.load_results(os.environ["BUILDUP_RESULTS"])["reliability"])
    got = {m: c[m].level for m in ("provider", "decision_quality", "creator", "risk")}
    assert got == {"provider": "tier", "decision_quality": "tier", "creator": "tier", "risk": "tier"}
    assert c["creator"].note and c["provider"].note


PAGES = ["overview", "players", "squad", "rankings", "teams", "replay", "situations", "clips", "method"]


@pytest.mark.parametrize("page", PAGES)
def test_pages_render(results, page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=60)
    at.session_state["results_dir"] = str(results)
    sys.path.insert(0, str(APP))
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_notes_only_speak_where_the_data_is_clear(results):
    from lib import narrative
    s = state.build(data.load_results(results))
    for p in s.players.index:
        prof = s.profile(p)
        notes = narrative.player_notes(prof, s.claims, p)
        assert len(notes) <= 3
        assert len({narrative.TEMPLATES[n.metric][0] for n in notes}) == len(notes)  # one per family
        for n in notes:
            assert s.claims[n.metric].level != "low"
            pa = prof.at[n.metric, "p_above"]
            assert pa >= narrative.LEAN or pa <= 1 - narrative.LEAN
    assert narrative.sentence("P. Kikianis", []) == ""
    two = [narrative.Note("goes long", "long_share", 0.4, ""), narrative.Note("carries it", "carry_share", 0.3, "")]
    assert narrative.sentence("P. Kikianis", two) == "Kikianis goes long and carries it."


def test_no_option_line_is_descriptive_and_needs_30_touches(results):
    from lib import narrative
    no = data.load_results(results)["no_option"]
    assert "recycled within 1.5 s" in narrative.no_option_line(no.iloc[0])
    assert narrative.no_option_line(no.iloc[1]) == ""      # 25 touches
    assert narrative.no_option_line(None) == ""


def test_best_option_can_flip_with_kappa(results):
    o = data.load_results(results)["options"]
    flips = data.flip_decisions(o)
    assert len(flips)
    spans = data.best_by_kappa(o[o["decision_id"] == flips.iloc[0]])
    assert len(spans) >= 2 and spans[0][0] == 0.0 and spans[-1][1] == 3.0


def test_cli_demo_and_report(tmp_path):
    from buildup.cli import main
    assert main(["demo", "--no-app", "--out", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo" / "DEMO.txt").exists()
    assert data.load_results(tmp_path / "demo").demo
    assert main(["report", "--team", "Harbour City (demo)", "--results", str(tmp_path / "demo"),
                 "--out", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "report_harbour_city_demo.pdf").exists()


def test_demo_prints_one_valued_decision(tmp_path, capsys):
    from buildup.cli import main
    assert main(["demo", "--no-app", "--out", str(tmp_path / "demo")]) == 0
    out = capsys.readouterr().out
    assert "every option valued" in out and out.count("<- played") == 1 and out.count("<- best") == 1


def test_hero_picks_a_three_option_missed_decision(results):
    sys.path.insert(0, str(APP.parent / "scripts"))
    import hero_figure
    o = data.load_results(results)["options"]
    did = hero_figure.pick_decision(o)
    d = o[o["decision_id"] == did]
    assert len(d) == 3 and not d.loc[d["chosen"], "is_best"].iloc[0]


def test_team_page_with_a_team_picked(results):
    """The pitch map, scouting card and drivers render for a picked team, in and out of possession."""
    from streamlit.testing.v1 import AppTest
    from lib.demo import TEAMS
    at = AppTest.from_file(str(APP / "views" / "teams.py"), default_timeout=60)
    at.session_state["results_dir"] = str(results)
    at.run()
    at.selectbox[0].set_value(TEAMS[0]).run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("How to press them" in h.value for h in at.subheader)
    at.session_state["shape_state"] = "Out of possession"
    at.run()
    assert not at.exception, [e.message for e in at.exception]


@pytest.mark.parametrize("third", ["own", "middle", "final"])
def test_situations_every_third(results, third):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "views" / "situations.py"), default_timeout=60)
    at.session_state["results_dir"] = str(results)
    at.session_state["press_third"] = third
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.tabs) == 5
