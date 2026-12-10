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
```bash
python scripts/option_value.py     --data ../opendata/data --out outputs    # option value, decisions (~10 min)
python scripts/fingerprint.py --data ../opendata/data --buildup outputs --out outputs
python scripts/clips.py       --results outputs --out outputs
python scripts/evidence.py    --results outputs                         # evidence.json: every README number
python scripts/figures.py     --results outputs --out figures
buildup app --results outputs                                         # same as: streamlit run app/explorer.py -- --results outputs
```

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

To reproduce the exact environment: `pip install -r requirements-lock.txt && pip install -e . --no-deps`.

No data is committed. Licence: MIT ([LICENSE.md](../LICENSE.md)).
