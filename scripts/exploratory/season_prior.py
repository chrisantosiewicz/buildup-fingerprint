"""Does a prior from SkillCorner season aggregates make player quality estimates more accurate out of sample?

For each quality measure, estimate each player on odd matches two ways and score both on even matches (then swap):
  A  current: empirical-Bayes shrinkage to the position mean (split-half calibrated)
  B  season prior: shrink instead to position mean + ridge prediction from the player's season passing aggregates
Season aggregates cover the whole season, including the 20 sample matches (~10-20% overlap per player): noted as a caveat.
"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from buildup.fingerprint import METRICS, _rows

d = pd.read_parquet("out11/decisions_style.parquet"); p = pd.read_parquet("out11/possessions_style.parquet")
A = pd.read_csv("dl/opendata/data/aggregates/aus1league_passingaggregates_20242025.csv").dropna(subset=["pass_count_attempted_total"])
pct = lambda s: s / 100 if s.max() > 1.5 else s
A["cmp_above_exp"] = pct(A.pass_pct_completed) - pct(A.pass_avgxpass_attempted)
att = A.pass_count_attempted_p30tip
A["dangerous_share"] = A.pass_count_dangerous_attempted_p30tip / att
A["dangerous_take"] = A.pass_count_dangerous_attempted_p30tip / A.passopportunity_count_dangerous_p30tip
A["linebreak_share"] = A.pass_count_linebreak_attempted_p30tip / att
A["linebreak_take"] = A.pass_count_linebreak_attempted_p30tip / A.passopportunity_count_linebreak_p30tip
A["shot10_rate"] = A.pass_count_shotwithin10s_p30tip / att
A["long_share"] = A.pass_count_longrange_attempted_p30tip / att
A["xpass"] = pct(A.pass_avgxpass_attempted)
F = ["cmp_above_exp", "dangerous_share", "dangerous_take", "linebreak_share", "linebreak_take", "shot10_rate", "long_share", "xpass"]
A = A.replace([np.inf, -np.inf], np.nan)
for c in F: A[c] = A[c].fillna(A[c].median())
A["_w"] = A.performance_count
S = A.groupby("player_id").apply(lambda g: pd.Series({**{c: np.average(g[c], weights=g["_w"]) for c in F}, "games": g["_w"].sum()}))
S = S[S.games >= 5]

def eb(df, col, prior_dev=None):
    """Half-calibrated EB. df rows of one half; returns per-player shrunk deviation from position mean."""
    pass

def run(m):
    rows = _rows(m, d, p).copy()
    idcol = "passer_id" if m.source == "dec" else "player_id"
    pos = rows.groupby("player")["pos_group"].agg(lambda s: s.mode().iloc[0])
    rows["pos_group"] = rows["player"].map(pos)
    pid = rows.groupby("player")[idcol].agg(lambda s: s.mode().iloc[0])
    rank = {mid: i for i, mid in enumerate(sorted(rows.match_id.unique()))}
    rows["half"] = rows.match_id.map(rank) % 2
    rows["dev"] = rows[m.column] - rows.groupby("pos_group")[m.column].transform("mean")
    # calibrate noise sigma2 and tau2 on the two halves (all players with >=8 per half)
    h = rows.groupby(["player", "half"])["dev"].agg(["mean", "size"]).unstack()
    hh = h[(h[("size", 0)] >= 8) & (h[("size", 1)] >= 8)]
    sigma2 = float(np.mean((hh[("mean", 0)] - hh[("mean", 1)]) ** 2 / (1 / hh[("size", 0)] + 1 / hh[("size", 1)])))
    tau2 = max(float(np.cov(hh[("mean", 0)], hh[("mean", 1)])[0, 1]), 1e-12)
    out = {}
    res = []
    for est_half in (1, 0):
        a = rows[rows.half == est_half].groupby("player").agg(n=("dev", "size"), dev=("dev", "mean"))
        b = rows[rows.half != est_half].groupby("player").agg(n_b=("dev", "size"), dev_b=("dev", "mean"))
        j = a.join(b, how="inner"); j = j[(j.n >= 20) & (j.n_b >= 20)]
        j["pid"] = j.index.map(pid); j["pos"] = j.index.map(pos)
        j = j[j.pid.isin(S.index)]
        X = S.loc[j.pid, F].values; X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); X = np.nan_to_num(X)
        # season features within position
        Xd = pd.DataFrame(X, index=j.index).sub(pd.DataFrame(X, index=j.index).groupby(j.pos.values).transform("mean")).values
        # A: shrink to 0 (position mean)
        se2 = sigma2 / j.n
        B = tau2 / (tau2 + se2)
        j["est_A"] = B * j.dev
        # B: prior mean from season, fitted on the ESTIMATION half only, leave-one-player-out
        pri = np.zeros(len(j))
        for i in range(len(j)):
            mask = np.arange(len(j)) != i
            r = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(Xd[mask], j.dev.values[mask], sample_weight=(1 / (tau2 + se2.values[mask])))
            pri[i] = r.predict(Xd[i:i + 1])[0]
        # residual between-player variance after the prior
        tau2_res = max(tau2 - np.var(pri), tau2 * 0.2)
        B2 = tau2_res / (tau2_res + se2)
        j["prior"] = pri
        j["est_B"] = pri + B2 * (j.dev - pri)
        j["est_prior_only"] = pri
        res.append(j.assign(est_half=est_half))
    r = pd.concat(res)
    for k in ["est_A", "est_B", "est_prior_only", "dev"]:
        out[k] = round(float(np.mean([g[k].corr(g.dev_b) for _, g in r.groupby("est_half")])), 3)
    out["players"] = int(r.groupby("est_half").size().mean())
    out["rmse_A"] = round(float(np.sqrt(((r.est_A - r.dev_b) ** 2).mean())), 6)
    out["rmse_B"] = round(float(np.sqrt(((r.est_B - r.dev_b) ** 2).mean())), 6)
    return out

R = {m.key: run(m) for m in METRICS if m.kind == "quality"}
for m in METRICS:
    if m.key in ("risk", "forwardness", "long_share"): R[m.key] = run(m)
print(json.dumps(R, indent=1))
json.dump(R, open("out11/season_prior.json", "w"), indent=1)
