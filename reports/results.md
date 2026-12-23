# Results

## Phase 1 — Data pipeline

- Date: 2026-10-16
- Source: `https://raw.githubusercontent.com/hudl/open-data/master/data` (pulled 2026-10-16; latest `match_updated` in competitions.json: 2026-05-26T13:35:19)
- Matches cached: 3960 of 3961; failed: 1 (events 3912553, `IncompleteRead`; a rerun was blocked by the joblock free-RAM guard (about 3.5 GB free, below the 4 GB floor), match 3912553 is permanently excluded by decision (2026-10-16); the dataset is final at 3960 of 3961 matches and shots.parquet excludes it)
- Total shots: 101194 across 3960 matches (includes penalties and shoot-outs)

### Summary by competition

The summary table and the sanity-check numbers are printed by `python -m src.shots`; the match counts by `python -m src.load`. Hand-written (not script output): the pull date, the latest `match_updated` value, the failed-match id and its error, and the free-RAM figure.

Counts include all shots; penalty and shoot-out columns show how many are included. `goals` includes penalty and shoot-out goals.

| competition | shots | goals | goal_rate | penalties | shootout | no_freeze_frame | no_ff_pct |
|---|---|---|---|---|---|---|---|
| La Liga | 21181 | 2653 | 0.125 | 245 | 0 | 206 | 1.0 |
| FA Women's Super League | 11816 | 1378 | 0.117 | 105 | 0 | 90 | 0.8 |
| Premier League | 10837 | 1082 | 0.100 | 102 | 0 | 79 | 0.7 |
| Ligue 1 | 10346 | 1105 | 0.107 | 111 | 0 | 101 | 1.0 |
| Serie A | 10033 | 955 | 0.095 | 121 | 0 | 117 | 1.2 |
| Liga F | 6166 | 740 | 0.120 | 52 | 0 | 50 | 0.8 |
| NWSL | 4571 | 436 | 0.095 | 47 | 0 | 44 | 1.0 |
| FIFA World Cup | 3904 | 443 | 0.113 | 134 | 80 | 126 | 3.2 |
| Serie A Women | 3701 | 388 | 0.105 | 45 | 0 | 43 | 1.2 |
| Frauen Bundesliga | 3300 | 407 | 0.123 | 34 | 0 | 33 | 1.0 |
| Indian Super league | 3095 | 345 | 0.111 | 42 | 8 | 39 | 1.3 |
| Women's World Cup | 2992 | 327 | 0.109 | 103 | 50 | 85 | 2.8 |
| UEFA Euro | 2629 | 281 | 0.107 | 91 | 62 | 77 | 2.9 |
| UEFA Women's Euro | 1794 | 214 | 0.119 | 61 | 37 | 53 | 3.0 |
| 1. Bundesliga | 1756 | 200 | 0.114 | 18 | 0 | 17 | 1.0 |
| African Cup of Nations | 1244 | 159 | 0.128 | 82 | 60 | 67 | 5.4 |
| Copa America | 790 | 95 | 0.120 | 49 | 39 | 41 | 5.2 |
| Champions League | 594 | 74 | 0.125 | 33 | 27 | 29 | 4.9 |
| Major League Soccer | 146 | 12 | 0.082 | 0 | 0 | 0 | 0.0 |
| UEFA Europa League | 89 | 8 | 0.090 | 2 | 0 | 2 | 2.2 |
| Copa del Rey | 74 | 8 | 0.108 | 1 | 0 | 1 | 1.4 |
| Liga Profesional | 56 | 6 | 0.107 | 0 | 0 | 0 | 0.0 |
| North American League | 50 | 3 | 0.060 | 0 | 0 | 0 | 0.0 |
| FIFA U20 World Cup | 30 | 4 | 0.133 | 1 | 0 | 1 | 3.3 |
| ALL | 101194 | 11323 | 0.112 | 1479 | 363 | 1301 | 1.3 |

### Sanity checks

- Non-penalty, non-shoot-out shots: 99715; goal rate 0.1026 (expected band 0.09-0.13).
- Duplicate `shot_id`: 0.
- `sb_xg` nulls: 0.
- Freeze-frame coverage: 98.7% of all shots have a freeze frame (1301 missing, 1.3%). Non-penalty, non-shoot-out shots missing a freeze frame (`no_ff_non_penalty`): 0 of 99715, so non-penalty coverage is 100%. Every gap is a penalty or shoot-out shot; the higher `no_ff_pct` in tournaments (2.8-5.4%) only reflects their larger share of penalties and shoot-outs.

### Notes

- 3960 matches, more than the ~3,500 expected; the open-data repo has grown.
- Shoot-out shots (period 5): 363, kept in the table and flagged `is_shootout`; they must be excluded from modelling along with penalties.
- The 3960 files cached before the atomic-write change were re-serialised by `json.dump` (same content, not byte-identical to upstream); files fetched from now on are written byte-identical.
- No model metrics at this stage (see Phase 2 below).

## Phase 2 — Baseline

- Date: 2026-10-16
- Commands: `joblock.py run -- .venv/bin/python -m src.train`, then `joblock.py run -- .venv/bin/python -m src.evaluate`
- Population: non-penalty shots. Split grouped by `match_id` (seed 42): train 79565 shots / 3168 matches, test 20150 shots / 792 matches (20.0% of matches). The split is committed as `data/processed/split.parquet`, so the test set stays fixed if the dataset grows.
- Model: standardised logistic regression on `distance_m` and `angle_rad`, no resampling or class weights. Standardised coefficients: distance_m -0.5645, angle_rad +0.3602, intercept -2.4557 (farther lowers xG, wider angle raises it).
- Constant baseline: goal rate on the train fold applied to every test shot. StatsBomb xG (`sb_xg`) is a benchmark only, never a feature.

### Test-fold metrics

| model | log_loss | brier | auc | mean_pred | goal_rate |
|---|---|---|---|---|---|
| constant (train goal rate) | 0.3284 | 0.0912 | 0.500 | 0.103 | 0.101 |
| phase2 logreg | 0.2913 | 0.0829 | 0.744 | 0.103 | 0.101 |
| StatsBomb xG | 0.2633 | 0.0750 | 0.810 | 0.096 | 0.101 |

- Gap to StatsBomb xG, log loss: +0.0280 (logreg worse).
- Gap to StatsBomb xG, Brier: +0.0079 (logreg worse).

![Phase 2 reliability](figures/phase2_reliability.png)

Reliability (decile bins, test fold):
- Below about 0.2, both curves are within about 0.03 of the diagonal.
- In its top decile the logreg slightly overpredicts (about 0.32 predicted vs 0.30 observed).
- StatsBomb's top bin reaches about 0.40 predicted vs 0.42 observed, so it separates high-xG chances better. Decile bins compress the upper range.

Hand-written (not script output): the date, the gap lines (differences of the table values), and the reliability commentary (read from the figure). The table, counts and coefficients are pasted from `src.train` / `src.evaluate` output.

Data: StatsBomb open data (https://github.com/hudl/open-data).
