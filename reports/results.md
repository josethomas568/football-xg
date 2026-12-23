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
- Population: non-penalty shots. Split grouped by `match_id` (seed 42): train 79565 shots / 3168 matches, test 20150 shots / 792 matches (20.0% of matches). The split is committed as `data/processed/split.parquet`, so existing matches keep their fold if the dataset grows (new matches are assigned by a hash of `match_id`, so some can join the test set).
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

The current `src.evaluate` writes only the Phase 3 figure. This one is produced by running `src.train` then `src.evaluate` at commit 67f2641.

Reliability (decile bins, test fold):
- Below about 0.2, both curves are within about 0.03 of the diagonal.
- In its top decile the logreg slightly overpredicts (about 0.32 predicted vs 0.30 observed).
- StatsBomb's top bin reaches about 0.40 predicted vs 0.42 observed, so it separates high-xG chances better. Decile bins compress the upper range.

Hand-written (not script output): the date, the gap lines (differences of the table values), and the reliability commentary (read from the figure). The table, counts and coefficients are pasted from `src.train` / `src.evaluate` output.

Data: StatsBomb open data (https://github.com/hudl/open-data).

## Phase 3 — Context features

- Date: 2026-12-22
- Commands, each through `joblock.py run --`: `.venv/bin/python -m src.shots` (rebuilds `shots.parquet` with the new columns), `-m src.train`, `-m src.evaluate`
- Population, split and regularisation are as in Phase 2: non-penalty shots, train 79565 shots / 3168 matches, test 20150 shots / 792 matches, no resampling or class weights.
- Model: logistic regression (C=1) on standardised `distance_m` and `angle_rad`, one-hot categories (those with fewer than 100 training shots share one column) and 0/1 flags.

### Features

Only what is known when the ball is struck, with one apparent exception: the Corner category of `shot_type` (see the coefficient notes).

- Geometry: `distance_m`, `angle_rad`.
- Categorical: `body_part`, `technique`, `shot_type`, `play_pattern`, `assist_type` (through ball, cutback, cross, other, none; taken from the key pass).
- Flags: `first_time`, `under_pressure`, `one_on_one`, `open_goal`, `aerial_won`, `redirect`, `follows_dribble`.

Left out:

- `sb_xg`: the benchmark, never a feature.
- `outcome`, `end_x`, `end_y`, `end_z`, `deflected`, `saved_to_post`, `saved_off_target`: they describe what happened after the strike.
- `goal_assist`, `shot_assist` on the key pass: `goal_assist` is only set when the shot was scored, so the pair leaks the outcome. `assist_type` never reads them.

### Test-fold metrics

| model | log_loss | brier | auc | mean_pred | goal_rate |
|---|---|---|---|---|---|
| constant (train goal rate) | 0.3284 | 0.0912 | 0.500 | 0.103 | 0.101 |
| phase2 logreg | 0.2913 | 0.0829 | 0.744 | 0.103 | 0.101 |
| phase3 logreg | 0.2704 | 0.0772 | 0.794 | 0.103 | 0.101 |
| StatsBomb xG | 0.2633 | 0.0750 | 0.810 | 0.096 | 0.101 |

Gap to StatsBomb xG (model minus benchmark; positive means worse):

| model | log_loss_gap | brier_gap |
|---|---|---|
| constant (train goal rate) | +0.0651 | +0.0162 |
| phase2 logreg | +0.0280 | +0.0079 |
| phase3 logreg | +0.0071 | +0.0023 |

`test shots=20150 test matches=792 train shots=79565 train matches=3168`

- Gain over Phase 2: log loss 0.2913 to 0.2704 (-0.0209), Brier 0.0829 to 0.0772 (-0.0057).
- The gap to StatsBomb xG fell from +0.0280 to +0.0071 in log loss and from +0.0079 to +0.0023 in Brier. StatsBomb is still ahead on both.

### Coefficients

```
phase3_logreg: coef={'distance_m': -0.827, 'angle_rad': 0.4703, 'body_part_Head': -0.6497, 'body_part_Left Foot': 0.2857, 'body_part_Other': -0.3525, 'body_part_Right Foot': 0.3277, 'technique_Backheel': -1.1772, 'technique_Diving Header': 0.8073, 'technique_Half Volley': -0.2769, 'technique_Lob': 1.2936, 'technique_Normal': 0.2299, 'technique_Overhead Kick': -0.841, 'technique_Volley': -0.4245, 'shot_type_Free Kick': -1.1094, 'shot_type_Open Play': -2.0357, 'shot_type_infrequent_sklearn': 2.7563, 'play_pattern_From Corner': -0.481, 'play_pattern_From Counter': 0.1795, 'play_pattern_From Free Kick': -0.1051, 'play_pattern_From Goal Kick': 0.0786, 'play_pattern_From Keeper': -0.0885, 'play_pattern_From Kick Off': -0.0873, 'play_pattern_From Throw In': -0.0735, 'play_pattern_Other': 0.1792, 'play_pattern_Regular Play': 0.0094, 'assist_type_cross': -0.2982, 'assist_type_cutback': -0.387, 'assist_type_none': -0.1525, 'assist_type_other': -0.2397, 'assist_type_through_ball': 0.6886, 'first_time': 0.0994, 'under_pressure': -0.0805, 'one_on_one': 0.3852, 'open_goal': 1.1233, 'aerial_won': -0.4875, 'redirect': -0.1277, 'follows_dribble': 0.3846} intercept=-0.5969
```

Largest by size:

| feature | coefficient |
|---|---|
| shot_type_infrequent_sklearn | +2.7563 |
| shot_type_Open Play | -2.0357 |
| technique_Lob | +1.2936 |
| technique_Backheel | -1.1772 |
| open_goal | +1.1233 |
| shot_type_Free Kick | -1.1094 |

- One-hot columns keep every category, so read a category against the others in its group, not as an effect on its own.
- `shot_type_infrequent_sklearn` is the shared column for direct Corner and Kick Off shots (25 training shots). Its large value should not be read as a finding: the shots are very few, and the Corner ones appear to be selected by outcome. The whole table has only 33 Corner shots in 3960 matches, 18 of them goals (54.5%), each with a StatsBomb xG of at most 0.0002. A direct corner appears to be logged as a shot mainly when it goes in or nearly does, so the category carries information about the result (an inference; StatsBomb's logging rule was not checked). The test fold has 11 Corner / Kick Off shots, 3 of them goals. Refitting and scoring without Corner / Kick Off shots in either fold moves the Phase 3 log loss gap to StatsBomb from +0.0071 to +0.0080; the Brier gap stays +0.0023.
- `distance_m` (-0.827) and `angle_rad` (+0.4703) are per standard deviation, so they are not on the same scale as the 0/1 columns.
- `technique_Lob`: non-penalty lobs score 25.6% against a mean StatsBomb xG of 14.5%, so the label may be partly applied with hindsight; this is a suspicion, not shown.

![Phase 3 reliability](figures/phase3_reliability.png)

Reliability (decile bins, test fold):
- The Phase 3 curve stays within about 0.02 of the diagonal in every bin.
- Its top bin is about 0.39 predicted vs 0.39 observed. Phase 2 reached only about 0.32 predicted, so Phase 3 separates high-xG chances much better, over a range close to StatsBomb's.

Hand-written (not script output): the date, the gain and gap-change lines (differences of the table values), the choice of largest coefficients, the Corner / Kick Off membership and 25-shot count (from a one-off check of the training fold), the Corner counts and StatsBomb xG ceiling, the Corner / Kick Off test-fold counts, the gaps without those shots and the lob goal rate and mean xG (one-off checks), and the reliability commentary (read from the figure). The two tables, the test/train counts line and the coefficient line are pasted from `src.evaluate` / `src.train` output.

Data: StatsBomb open data (https://github.com/hudl/open-data).
