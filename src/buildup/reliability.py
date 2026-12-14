"""How much can a sample tell you about each individual? A small, sport-agnostic toolkit.

Input: any long table with one row per action (or per action-level value), an entity column
(player, team, shooter, pitcher...), an occasion column (match, game, session) and a value.
Optionally a group column (position) to compare entities only with their peers.

    from buildup.reliability import split_half, shrink, games_needed

    sh = split_half(df, "made", entity="player", occasion="game_id", group="position")
    sh.r, sh.reliability, sh.n_entities, sh.ci95          # odd vs even occasions, Spearman-Brown projected
    est = shrink(df, "made", entity="player", occasion="game_id", group="position")
    est[["n", "raw", "estimate", "lo80", "hi80", "p_above", "tier"]]
    games_needed(sh.reliability, target=0.8, occasions_now=3)   # occasions per entity to reach 0.8

Method
------
- **Split half.** Occasions are ranked and split odd / even, so both halves see the same mix of
  opponents and conditions. Per-entity means (minus the group mean, if given) are correlated across
  halves (r). Spearman-Brown projects it to the full sample: R = 2r / (1 + r).
- **Shrinkage.** Empirical Bayes, calibrated on the same halves so occasion-level shocks count as noise:
  tau^2 (true between-entity variance) = covariance of the two half-means; sigma^2 (per-action noise) =
  mean of (h0 - h1)^2 / (1/n0 + 1/n1). Each entity's deviation from its group is shrunk by
  B = tau^2 / (tau^2 + sigma^2 / n), with posterior sd sqrt(B sigma^2 / n), an 80% interval and
  p_above = P(true deviation > 0).
- **Tiers.** "above average" when p_above >= 0.8, "below average" when <= 0.2, else "around average".
- **Projection.** Data needed for a target reliability T, as a multiple of today's: T(1 - R) / (R(1 - T)).
- **Weights (optional).** Pass `weight=` (a column of non-negative weights) to count some actions more than
  others, e.g. a decision by how much was at stake. Group and entity means become weighted means, and the
  sample size behind each mean is the effective n, (sum w)^2 / sum w^2, so a few heavy actions don't
  pass for many.

Nothing here is football-specific. The football pipeline (buildup.fingerprint) calls these functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = ["SplitHalf", "spearman_brown", "split_half", "shrink", "tier", "data_multiple", "games_needed", "report"]

Z80 = float(norm.ppf(0.9))


@dataclass(frozen=True)
class SplitHalf:
    r: float               # odd vs even correlation of per-entity means
    reliability: float     # Spearman-Brown projection to the full sample (negative r -> 0)
    n_entities: int        # entities with at least min_per_half actions in both halves
    ci95: tuple[float, float]  # Fisher interval on r

    def as_dict(self) -> dict:
        return {"split_half_r": self.r, "full_sample_reliability": self.reliability, "n": self.n_entities,
                "r_95ci": list(self.ci95)}


def spearman_brown(r: float, k: float = 2.0) -> float:
    """Reliability of a sample k times as large as the one that gave r."""
    if not np.isfinite(r):
        return np.nan
    return k * r / (1 + (k - 1) * r)


def _fisher(r: float, n: int) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return (np.nan, np.nan)
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return (round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3))


def _wmean(d: pd.DataFrame, by, value: str, weight: str | None) -> pd.DataFrame:
    """Per-group mean and sample size; with a weight, the weighted mean and the effective n."""
    if weight is None:
        return d.groupby(by)[value].agg(["mean", "size"])
    t = d.assign(_wx=d[value] * d[weight], _w2=d[weight] ** 2)
    g = t.groupby(by).agg(_wx=("_wx", "sum"), _w=(weight, "sum"), _w2=("_w2", "sum"), count=(value, "size"))
    out = pd.DataFrame({"mean": g["_wx"] / g["_w"], "size": g["_w"] ** 2 / g["_w2"], "count": g["count"]})
    return out[g["_w"] > 0]


def _group_mean(d: pd.DataFrame, group: str, value: str, weight: str | None) -> pd.Series:
    return _wmean(d, group, value, weight)["mean"]


def _halves(df: pd.DataFrame, occasion: str, occasion_rank: dict | None) -> pd.Series:
    rank = occasion_rank or {o: i for i, o in enumerate(sorted(df[occasion].unique()))}
    return df[occasion].map(rank) % 2


def split_half(df: pd.DataFrame, value: str, entity: str = "player", occasion: str = "match_id",
               group: str | None = None, min_per_half: int = 15, occasion_rank: dict | None = None,
               weight: str | None = None) -> SplitHalf:
    """Odd vs even occasion agreement of per-entity means, optionally within group and weighted.

    `min_per_half` counts actions (rows), weighted or not.
    """
    d = df[df[value].notna()].assign(_half=lambda x: _halves(x, occasion, occasion_rank))
    v = value
    if group:
        d["_dev"] = d[value] - d[group].map(_group_mean(d, group, value, weight))
        v = "_dev"
    a = _wmean(d, [entity, "_half"], v, weight)
    if weight is None:
        a = a.assign(count=a["size"])
    a = a.unstack()
    if ("count", 0) not in a or ("count", 1) not in a:
        return SplitHalf(np.nan, 0.0, 0, (np.nan, np.nan))
    a = a[(a[("count", 0)] >= min_per_half) & (a[("count", 1)] >= min_per_half)]
    r = float(a[("mean", 0)].corr(a[("mean", 1)])) if len(a) > 2 else np.nan
    rel = spearman_brown(max(r, 0.0)) if np.isfinite(r) else 0.0
    return SplitHalf(round(r, 3), round(float(rel), 2), int(len(a)), _fisher(r, len(a)))


def tier(p: float, cut: float = 0.8) -> str:
    if p >= cut:
        return "above average"
    if p <= 1 - cut:
        return "below average"
    return "around average"


def shrink(df: pd.DataFrame, value: str, entity: str = "player", occasion: str = "match_id",
           group: str | None = None, min_per_half: int = 15, cut: float = 0.8,
           weight: str | None = None) -> pd.DataFrame:
    """Empirical-Bayes estimate per entity, calibrated on odd/even halves, optionally weighted.

    Returns one row per entity: n, group, group_mean, raw, estimate, sd, lo80, hi80, p_above, tier, B.
    With a weight, means are weighted and the noise term uses the effective n (column n_eff; n stays the
    action count). The variance components are in df.attrs (tau2, sigma2, entities_in_calibration).
    """
    d = df[df[value].notna()].assign(_half=lambda x: _halves(x, occasion, None))
    if group is None:
        d = d.assign(_group="all")
        group = "_group"
    gmean = _group_mean(d, group, value, weight)
    d["_dev"] = d[value] - d[group].map(gmean)
    h = _wmean(d, [entity, "_half"], "_dev", weight)
    if weight is None:
        h = h.assign(count=h["size"])
    h = h.unstack()
    h = h[(h[("count", 0)] >= min_per_half) & (h[("count", 1)] >= min_per_half)]
    if len(h) < 3:
        raise ValueError(f"need at least 3 entities with {min_per_half}+ actions in both halves, got {len(h)}")
    h0, h1, n0, n1 = h[("mean", 0)], h[("mean", 1)], h[("size", 0)], h[("size", 1)]
    tau2 = max(float(np.cov(h0, h1)[0, 1]), 1e-12)
    sigma2 = float(np.mean((h0 - h1) ** 2 / (1 / n0 + 1 / n1)))
    e = _wmean(d, entity, "_dev", weight)
    s = pd.DataFrame({"n": d.groupby(entity).size(), "n_eff": e["size"], "dev": e["mean"],
                      "group": d.groupby(entity)[group].first()}).dropna(subset=["dev"])
    s["group_mean"] = s["group"].map(gmean)
    s["raw"] = s["group_mean"] + s["dev"]
    se2 = sigma2 / s["n_eff"]
    s["B"] = tau2 / (tau2 + se2)
    s["estimate"] = s["group_mean"] + s["B"] * s["dev"]
    s["sd"] = np.sqrt(s["B"] * se2)
    s["lo80"], s["hi80"] = s["estimate"] - Z80 * s["sd"], s["estimate"] + Z80 * s["sd"]
    s["p_above"] = norm.cdf(s["B"] * s["dev"] / s["sd"])
    s["tier"] = s["p_above"].map(lambda p: tier(p, cut))
    s.attrs.update(tau2=tau2, sigma2=sigma2, entities_in_calibration=int(len(h)))
    return s.drop(columns="dev" if weight else ["dev", "n_eff"])


def data_multiple(reliability: float, target: float) -> float:
    """How many times today's data a measure needs to reach `target` reliability."""
    if not 0 < reliability < 1 or not 0 < target < 1:
        return np.nan
    return target * (1 - reliability) / (reliability * (1 - target))


def games_needed(reliability: float, target: float, occasions_now: float) -> float:
    """Occasions per entity needed to reach `target`, given the typical entity has `occasions_now`."""
    return occasions_now * data_multiple(reliability, target)


def report(df: pd.DataFrame, values: list[str], entity: str = "player", occasion: str = "match_id",
           group: str | None = None, min_per_half: int = 15, targets=(0.5, 0.8)) -> pd.DataFrame:
    """One row per value column: split-half r, reliability, its interval and the occasions needed per target."""
    occ = float(df.groupby(entity)[occasion].nunique().median())
    rows = []
    for v in values:
        sh = split_half(df, v, entity, occasion, group, min_per_half)
        rows.append({"value": v, "r": sh.r, "reliability": sh.reliability, "r_95ci": sh.ci95, "entities": sh.n_entities,
                     **{f"occasions_for_{t}": round(games_needed(sh.reliability, t, occ), 1) for t in targets}})
    return pd.DataFrame(rows)
