# Using `buildup`: setup, pipeline and code layout

Build-up value and the Build-Up Fingerprint for SkillCorner open data (A-League 2024/25). The package began as a rest-defense study, which found no measurable effect and is kept as a documented result.

## Setup
Python 3.10–3.14 on Linux, macOS or Windows. CI (`.github/workflows/ci.yml`) runs the tests and the demo on Linux and Windows with Python 3.10, 3.12 and 3.14, once with the oldest supported version of every dependency, and once with the exact versions in `requirements-lock.txt` (Python 3.13), which produced the published results.

```bash
git lfs install
git clone https://github.com/SkillCorner/opendata.git        # ~2 GB with tracking
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,app]"
pytest
```

## Pipeline
Run from the repo root with SkillCorner's open data cloned beside it (`../opendata`). Steps in this order reproduce every number in the README and every page of the Explorer. Times are for a laptop with tracking.

```bash
D=../opendata/data     # PowerShell: $D = "../opendata/data"

# 1. Model: option value and decisions (~10 min with tracking; --no-tracking for events only)
python scripts/option_value.py   --data $D --out outputs
# 2. Player and team measures, reliability and tiers
python scripts/fingerprint.py    --data $D --buildup outputs --out outputs
python scripts/extra_traits.py   --data $D --results outputs      # off-ball runs, time on the ball in build-up
# 3. Checks the README cites
python scripts/selection_bias.py --data $D --results outputs      # IPW refit of P (Spearman 0.998)
python scripts/space_leak_check.py --data $D --out outputs        # optional: completion leak check
python scripts/tracking_parity.py  --data $D --out outputs        # optional: kloppy vs our loader, 20 matches
python scripts/clips.py          --results outputs --out outputs
python scripts/evidence.py       --results outputs                # evidence.json: every README number
# 4. Figures
python scripts/figures.py        --results outputs --out figures
python scripts/hero_figure.py    --results outputs --data $D      # Figure 1, the pinned Sydney FC decision
python scripts/dials.py          --results outputs --out figures  # Figure 2: best option pays off, and the dial table (dials.json)
# 5. Explorer pages: situations (short and clean under a press), team styles, full pass replay
python scripts/situations.py     --data $D --results outputs
python scripts/team_maps.py      --data $D --results outputs
python scripts/team_traits.py    --results outputs
python scripts/decision_frames.py --data $D --results outputs
buildup app --results outputs     # same as: streamlit run app/explorer.py -- --results outputs
```

Where the README's numbers come from: option value, completion, progression and the like-for-like comparison from steps 1 and 3 (`evidence.json`); reliability, provider, decision quality and team axes from step 2 (`metric_reliability.csv`, `fingerprint_results.json`); short and clean under a press from `situations.py` (`situations.json`); the dial table from `dials.py` (`dials.json`).

Try it without the data (synthetic teams and players, about two minutes including the install):
```bash
pip install -e ".[app]"
buildup demo                      # prints one decision with every option valued, then opens the Explorer
buildup demo --no-app --out demo  # data and the printed decision only
```

One-page team report (PDF and PNG) and the hero decision figure and video clip:
```bash
buildup report --team "Melbourne City" --results outputs --out reports     # or --team all
python scripts/hero_figure.py --results outputs --data ../opendata/data    # figures/hero_decision.png, video/hero_replay.mp4
```

To host the app, bundle only what it reads (the option table becomes a slim parquet):
```bash
python scripts/export_app_data.py --results outputs --out app_data
streamlit run app/explorer.py -- --results app_data
```

`option_value.py` uses tracking by default for pass completion. Add `--no-tracking` to use SkillCorner's xPass only, which needs the event files alone.

Earlier studies:
- `scripts/turnover_danger.py`: turnover danger and exposure, events only.
- `scripts/rest_defense.py`: rest defense with tracking. It found no measurable effect (see [rest_defense.md](rest_defense.md)).

## Layout
- `src/buildup/io.py`, `tracking.py`: loading events, match metadata and tracking.
- `turnovers.py`, `outcomes.py`, `models.py`: open-play turnovers, danger outcomes, turnover-danger models.
- `options.py`: decision table from SkillCorner passing options, and the receiver's next situation.
- `space.py`: space around each option from tracking, 0.3 s before the pass.
- `progression.py`: progression-potential model (LightGBM, nested match-grouped CV, Optuna).
- `value.py`: turnover cost, completion model, option value, decisions.
- `fingerprint.py`: style and quality metrics, reliability, calibrated player estimates and tiers, team style axes.
- `features.py`: rest-defense features from tracking (the no-measurable-effect study).
- `scripts/`: runnable pipelines. `scripts/exploratory/`: the one-off analyses behind the decisions (they use scratch paths).
- `app/`: the Build-Up Explorer (Streamlit). `explorer.py` is the entry point; `lib/data.py` finds and checks the outputs, `lib/claims.py` decides what each metric may claim from its reliability (rank, tiers, or low confidence), `lib/profiles.py` turns percentiles into estimates with 80% ranges, and `views/` has one file per page.
- `tests/`: unit tests on synthetic data (no download needed).
- `scripts/readme_check.py`: checks the README against the cup limits (1,000 words, 2 figures or tables).

## Libraries and licenses
The project is new work for the Analytics Cup 2.0. It builds on these open-source libraries (ranges in `pyproject.toml`, exact versions in `requirements-lock.txt`):

| Library | Used for | License |
|---|---|---|
| kloppy | loading SkillCorner tracking | BSD-3-Clause |
| numpy, pandas, scipy | data handling and statistics | BSD-3-Clause |
| scikit-learn | completion and danger models, cross-validation | BSD-3-Clause |
| statsmodels | conditional logit for the like-for-like comparison | BSD-3-Clause |
| LightGBM | progression model | MIT |
| Optuna | nested hyperparameter tuning | MIT |
| pyarrow | parquet outputs | Apache-2.0 |
| matplotlib | figures | Matplotlib license (PSF-based, BSD-compatible) |
| mplsoccer | pitch drawings | MIT |
| Streamlit | the Build-Up Explorer | Apache-2.0 |
| plotly | interactive charts in the Explorer | MIT |
| pytest | tests | MIT |

Data: SkillCorner open data (A-League 2024/25), used under SkillCorner's terms and never committed.

To reproduce the exact environment: `pip install -r requirements-lock.txt && pip install -e . --no-deps`.

No data is committed. License: MIT ([LICENSE.md](../LICENSE.md)).
