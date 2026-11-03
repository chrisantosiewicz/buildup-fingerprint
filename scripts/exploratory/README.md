# Exploratory analyses

These are the one-off studies behind the numbers in the write-up. They're kept for transparency, not as part of the pipeline.

- Run them from a working folder that has the SkillCorner open data at `dl/opendata/data` and pipeline outputs in numbered folders. The later studies read `out10/` and `out11/`, the outputs of `scripts/option_value.py` and `scripts/fingerprint.py`. Earlier ones read `out4/` to `out8/`, which were intermediate runs of the same scripts while the models were being built.
- Adjust those paths to match your own setup.
- The pipeline scripts in `scripts/` take their paths as arguments and don't depend on anything here.
- Two of them feed the app and figures: `no_option.py` writes `no_option_players.csv` (the no-option line on player profiles) and `stories.py` writes `stories.json` (fig6). Both are optional: without them, that line and that figure are skipped.

| Script | What it checks |
|---|---|
| `style.py`, `comp.py`, `feat.py`, `dm2.py`, `creator2.py` | Early reliability and model-feature studies |
| `extval.py`, `extval10.py` | Our 20-match measures vs SkillCorner season aggregates |
| `space_eval.py`, `space_lag.py`, `space_leak.py`, `xpplus.py` | Tracking-based completion features and the first leak check (8 matches). `scripts/space_leak_check.py` reruns it on all 20 matches and is the one the evidence uses |
| `roles.py`, `robust.py` | Style clusters (dropped) and robustness to γ and κ |
| `bu_turnovers.py` | Chances conceded after build-up turnovers |
| `rel_up.py`, `rel_up2.py`, `rel_up3.py`, `risk_logit.py`, `risk_ext.py` | Making the risk and creator measures more reliable |
| `stories.py` | Safe pass vs back pass, dead-end receptions, and turning pressure into progress by team |
| `no_option.py` | When the player on the ball has no option ahead: how fast they recycle, and what it costs (the no-option line on player profiles) |
| `receiver_menu.py` | The receiver's next menu of options and build-up tempo, with the odd/even reliability check |
| `screen_extras.py` | Screening extra style measures with the odd/even check before adding any to the fingerprint |
| `season_prior.py` | Whether a prior from SkillCorner season aggregates makes player quality estimates more accurate out of sample |
