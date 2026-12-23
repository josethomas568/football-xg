# football-xg

Shot-level expected goals (xG) model built on free StatsBomb open data, benchmarked against StatsBomb's own xG. Full phased plan: see `docs/PLAN.md`. Work through it one phase at a time and stop for review at the end of each phase.

## Standing rules

- Python 3.11+. Dependencies in `requirements.txt`: pandas, pyarrow, numpy, scikit-learn, lightgbm, statsbombpy, mplsoccer, shap, matplotlib.
- Raw data goes in `data/raw/` and is gitignored. Processed tables go in `data/processed/` as Parquet.
- Train/test splits are always grouped by `match_id`. Never split shots from one match across train and test.
- Never use StatsBomb's `shot_statsbomb_xg` as a feature. It is the benchmark only.
- Never oversample, undersample or class-weight goals. It breaks calibration.
- Penalties and direct corners (`shot_type` "Corner") are excluded from the main model (report non-penalty xG). Own goals are dropped.
- StatsBomb pitch is 120 x 80 units; goal centre is at (120, 40), posts at y = 36 and 44. Convert to metres (105 x 68 pitch, goal 7.32 m wide) before computing distance and angle.
- Model selection uses log loss and Brier score, not AUC.
- Fix random seeds. Every result in `reports/` must be reproducible by running the scripts in `src/`.
- Anything published must credit StatsBomb as the data source (required by the open-data terms).
- Full data pulls run through `~/.claude/kit/joblock.py run -- <cmd>`.

## Layout

```
data/raw/          untouched StatsBomb JSON (gitignored)
data/processed/    shots.parquet, one row per shot; split.parquet, train/test split (tracked)
src/load.py        pull competitions, matches, events
src/shots.py       extract shots.parquet + summary, incl. assist type and pre-shot flags
src/features.py    geometry (Phase 4 adds freeze-frame features)
src/train.py       feature lists, categorical encoding, fit models, save to models/
src/evaluate.py    metrics, calibration plots, benchmark vs StatsBomb xG
tests/             pytest
notebooks/         exploration and figures
reports/           results tables and charts
```
