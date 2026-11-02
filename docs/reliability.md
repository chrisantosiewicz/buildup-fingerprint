# `buildup.reliability`: how much can a sample tell you about each individual?

A small, sport-agnostic module. Give it a long table with one row per action, an entity column, an occasion column and a value. It tells you how well the sample separates individuals. It returns calibrated estimates with intervals and tiers, and how many more occasions you would need.

```python
import pandas as pd
from buildup.reliability import split_half, shrink, games_needed, report

shots = pd.read_csv("free_throws.csv")      # shooter, position, game_id, made (0/1)

sh = split_half(shots, "made", entity="shooter", occasion="game_id", group="position", min_per_half=10)
print(sh.r, sh.reliability, sh.n_entities, sh.ci95)

est = shrink(shots, "made", entity="shooter", occasion="game_id", group="position", min_per_half=10)
print(est[["n", "raw", "estimate", "lo80", "hi80", "p_above", "tier"]].head())

print(games_needed(sh.reliability, target=0.8, occasions_now=3))
print(report(shots, ["made"], entity="shooter", occasion="game_id", group="position"))
```

- **split_half:** odd vs even occasions, per-entity means (within group if given), Spearman-Brown projected to the full sample, Fisher 95% interval.
- **shrink:** empirical Bayes calibrated on the same halves, so occasion-level shocks count as noise. Returns an 80% interval and P(above the group average), with a tier at 0.8.
- **data_multiple / games_needed:** how much more data a target reliability needs.

`tests/test_reliability.py` checks it on simulated basketball free throws with known true skill. It recovers the true reliability, shrinkage beats raw means, and the 80% intervals cover about 80% of the time. The football pipeline (`buildup.fingerprint`) uses the same functions.
