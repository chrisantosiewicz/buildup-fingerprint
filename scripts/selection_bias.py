"""Selection-bias check on progression potential P.

P is learned only on passes that were played (we only see the receiver's next options for those),
then applied to every option. If chosen options look different from unchosen ones, P could be
extrapolating. This script:
  1. fits a choice model, P(option is chosen | features available for every option), out of fold by match;
  2. reports overlap: propensity of chosen vs unchosen options, and standardised mean differences per feature;
  3. refits P with inverse-propensity weights (clipped at the 1st/99th percentile) and compares it with
     the unweighted refit: rank correlation across all options, and how often the best option by P,
     and by full option value V, stays the same within a decision.
Writes selection_bias.json (merged into evidence.json by evidence.py when present).

Usage: python scripts/selection_bias.py --data <opendata>/data --results outputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from buildup.io import load_all_events
from buildup.options import OPTION_CATEGORICAL, OPTION_NUMERIC, option_table, receiver_targets
from buildup.progression import DEFAULT_GBM, _gbm, _X

CHOICE_PARAMS = dict(DEFAULT_GBM, n_estimators=300)


def oof_choice(opts: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    y = opts["chosen"].astype(int).to_numpy()
    p = np.zeros(len(opts))
    for tr, te in GroupKFold(n_splits).split(opts, groups=opts["match_id"]):
        m = _gbm("clf", CHOICE_PARAMS).fit(_X(opts.iloc[tr]), y[tr])
        p[te] = m.predict_proba(_X(opts.iloc[te]))[:, 1]
    return np.clip(p, 1e-3, 1 - 1e-3)


def oof_P(opts: pd.DataFrame, train: pd.DataFrame, params: dict, weight: str | None, n_splits: int = 5) -> np.ndarray:
    pred = np.zeros(len(opts))
    matches = opts["match_id"].to_numpy()
    for _, te in GroupKFold(n_splits).split(opts, groups=matches):
        tr = train[~train["match_id"].isin(np.unique(matches[te]))]
        w = tr[weight].to_numpy() if weight else None
        m = _gbm("reg", params).fit(_X(tr), tr["next_best_ev"].astype(float), sample_weight=w)
        pred[te] = m.predict(_X(opts.iloc[te]))
    return np.clip(pred, 0, None)


def smd(a: pd.Series, b: pd.Series) -> float:
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def same_best(opts: pd.DataFrame, a: str, b: str) -> float:
    m = opts[opts.groupby("decision_id")["decision_id"].transform("size") >= 2]
    ia = m.groupby("decision_id")[a].idxmax()
    ib = m.groupby("decision_id")[b].idxmax()
    return float((ia == ib.reindex(ia.index)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="outputs")
    a = ap.parse_args()
    src = Path(a.results)
    params = json.load(open(src / "buildup_results.json"))["progression_params"]

    events = load_all_events(a.data)
    opts = option_table(events).reset_index(drop=True)
    targets = receiver_targets(events, opts)
    opts["propensity"] = oof_choice(opts)
    y = opts["chosen"].astype(int)
    out = {"options": int(len(opts)), "chosen": int(y.sum()),
           "choice_model_auc": round(float(roc_auc_score(y, opts["propensity"])), 3)}

    # overlap
    ch, un = opts[opts["chosen"]], opts[~opts["chosen"]]
    lo, hi = ch["propensity"].quantile([0.01, 0.99])
    out["overlap"] = {
        "propensity_quartiles_chosen": ch["propensity"].quantile([0.25, 0.5, 0.75]).round(3).tolist(),
        "propensity_quartiles_unchosen": un["propensity"].quantile([0.25, 0.5, 0.75]).round(3).tolist(),
        "unchosen_below_chosen_1st_pct": round(float((un["propensity"] < lo).mean()), 3),
        "unchosen_feature_values_outside_training_range": round(float(
            np.mean(np.any([(un[c] < ch[c].min()) | (un[c] > ch[c].max()) for c in OPTION_NUMERIC], axis=0))), 4),
        "standardised_mean_difference": {c: round(smd(ch[c].dropna(), un[c].dropna()), 2) for c in OPTION_NUMERIC},
    }
    out["overlap"]["features_with_abs_smd_over_0.25"] = [c for c, v in out["overlap"]["standardised_mean_difference"].items() if abs(v) > 0.25]

    # IPW refit
    train = opts[opts["chosen"]].merge(targets[["decision_id", "next_best_ev", "receiver_end_type"]], on="decision_id")
    train = train[train["receiver_end_type"] != "shot"].reset_index(drop=True)
    w = 1 / train["propensity"]
    w = w.clip(*w.quantile([0.01, 0.99]))
    train["ipw"] = w / w.mean()
    opts["P_unweighted"] = oof_P(opts, train, params, None)
    opts["P_weighted"] = oof_P(opts, train, params, "ipw")
    rho = spearmanr(opts["P_unweighted"], opts["P_weighted"]).statistic
    un_mask = ~opts["chosen"]
    rho_un = spearmanr(opts.loc[un_mask, "P_unweighted"], opts.loc[un_mask, "P_weighted"]).statistic
    # option value with each P (completion = SkillCorner xPass here, cost left out: only P changes)
    opts["V_unw"] = opts["xpass_completion"] * (opts["xthreat"] + opts["P_unweighted"])
    opts["V_w"] = opts["xpass_completion"] * (opts["xthreat"] + opts["P_weighted"])
    out["ipw_refit"] = {
        "training_rows": int(len(train)), "weight_range_after_clipping": [round(float(train["ipw"].min()), 2), round(float(train["ipw"].max()), 2)],
        "spearman_P_all_options": round(float(rho), 3), "spearman_P_unchosen_options": round(float(rho_un), 3),
        "mean_P_unweighted_mG": round(float(opts["P_unweighted"].mean() * 1000), 2),
        "mean_P_weighted_mG": round(float(opts["P_weighted"].mean() * 1000), 2),
        "same_best_option_by_P": round(same_best(opts, "P_unweighted", "P_weighted"), 3),
        "same_best_option_by_V_reward": round(same_best(opts, "V_unw", "V_w"), 3),
    }
    (src / "selection_bias.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
