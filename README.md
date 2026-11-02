# buildup (work in progress)

Build-up value and the Build-Up Fingerprint for SkillCorner open data (A-League 2024/25). The package began as a rest-defense study, which found no measurable effect and is kept as a documented result.

## Setup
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
python scripts/figures.py     --results outputs --out figures
streamlit run app/explorer.py -- --results outputs
```

Try it without the data (synthetic teams and players, about a minute):
```bash
pip install -e ".[app]"
buildup demo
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
- `scripts/rest_defense.py`: rest defense with tracking. It found no measurable effect (see `docs/rest_defense.md`).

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
- `tests/`: unit tests on synthetic data.

No data is committed. Licence: MIT (LICENSE.md).
