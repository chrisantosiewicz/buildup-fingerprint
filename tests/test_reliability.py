"""buildup.reliability on a non-football table: simulated basketball free throws with known truth."""
import numpy as np
import pandas as pd
import pytest

from buildup.reliability import data_multiple, games_needed, report, shrink, spearman_brown, split_half, tier


def free_throws(n_players=200, n_games=20, shots_per_game=6, tau=0.08, seed=1):
    rng = np.random.default_rng(seed)
    skill = np.clip(0.75 + rng.normal(0, tau, n_players), 0.05, 0.98)
    rows = [(f"P{i}", "guard" if i % 2 else "big", g, int(rng.random() < skill[i]))
            for i in range(n_players) for g in range(n_games) for _ in range(shots_per_game)]
    df = pd.DataFrame(rows, columns=["shooter", "role", "game_id", "made"])
    return df, pd.Series(skill, index=[f"P{i}" for i in range(n_players)])


def expected_reliability(skill, n_shots):
    tau2 = skill.var()
    noise = (skill * (1 - skill)).mean() / n_shots
    return tau2 / (tau2 + noise)


def test_split_half_recovers_known_reliability():
    df, skill = free_throws()
    sh = split_half(df, "made", entity="shooter", occasion="game_id", min_per_half=10)
    assert sh.n_entities == 200
    assert abs(sh.reliability - expected_reliability(skill, 120)) < 0.08
    assert sh.ci95[0] < sh.r < sh.ci95[1]


def test_group_and_shrinkage():
    df, skill = free_throws()
    est = shrink(df, "made", entity="shooter", occasion="game_id", group="role", min_per_half=10)
    assert set(est.columns) >= {"n", "raw", "estimate", "lo80", "hi80", "p_above", "tier", "B"}
    assert ((est["B"] > 0) & (est["B"] < 1)).all()
    # shrunk estimates sit closer to the truth than raw means
    t = skill.reindex(est.index)
    assert ((est["estimate"] - t) ** 2).mean() < ((est["raw"] - t) ** 2).mean()
    # the 80% interval covers the truth roughly 80% of the time
    cover = ((est["lo80"] <= t) & (t <= est["hi80"])).mean()
    assert 0.7 < cover < 0.9
    assert set(est["tier"]) <= {"above average", "around average", "below average"}


def test_no_signal_gives_low_reliability():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"team": rng.integers(0, 50, 20000), "week": rng.integers(0, 16, 20000), "y": rng.random(20000)})
    assert split_half(df, "y", entity="team", occasion="week", min_per_half=50).reliability < 0.35


def test_projection_formulas():
    assert spearman_brown(0.5) == pytest.approx(2 / 3)
    assert spearman_brown(spearman_brown(0.3, 2), 0.5) == pytest.approx(0.3)
    k = data_multiple(0.32, 0.8)
    assert spearman_brown(0.32, k) == pytest.approx(0.8)
    assert games_needed(0.32, 0.8, 3) == pytest.approx(3 * k)
    assert np.isnan(data_multiple(0.0, 0.8))
    assert tier(0.85) == "above average" and tier(0.1) == "below average" and tier(0.5) == "around average"


def test_report_table():
    df, _ = free_throws(n_players=60)
    df["made_twice"] = df["made"] * 2
    r = report(df, ["made", "made_twice"], entity="shooter", occasion="game_id", min_per_half=10)
    assert list(r["value"]) == ["made", "made_twice"]
    assert r["reliability"].iloc[0] == r["reliability"].iloc[1]   # scale-free
    assert (r["occasions_for_0.8"] >= r["occasions_for_0.5"]).all()


def test_equal_weights_match_unweighted():
    df, _ = free_throws(n_players=60)
    df = df.assign(w=1.0)
    a = split_half(df, "made", entity="shooter", occasion="game_id", group="role", min_per_half=10)
    b = split_half(df, "made", entity="shooter", occasion="game_id", group="role", min_per_half=10, weight="w")
    assert a.r == pytest.approx(b.r) and a.n_entities == b.n_entities
    s0 = shrink(df, "made", entity="shooter", occasion="game_id", group="role", min_per_half=10)
    s1 = shrink(df, "made", entity="shooter", occasion="game_id", group="role", min_per_half=10, weight="w")
    assert np.allclose(s0["estimate"], s1.loc[s0.index, "estimate"])
    assert np.allclose(s1["n_eff"], s1["n"])


def test_weights_downweight_noise_actions():
    """Shots that carry no signal (coin flips) get weight ~0: the weighted measure repeats better."""
    df, _ = free_throws(n_players=150, tau=0.1, seed=3)
    rng = np.random.default_rng(4)
    noise = rng.random(len(df)) < 0.6
    df.loc[noise, "made"] = (rng.random(noise.sum()) < 0.75).astype(int)
    df["w"] = np.where(noise, 0.01, 1.0)
    plain = split_half(df, "made", entity="shooter", occasion="game_id", min_per_half=10)
    weighted = split_half(df, "made", entity="shooter", occasion="game_id", min_per_half=10, weight="w")
    assert weighted.r > plain.r
