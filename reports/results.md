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

- Date: 2026-10-16. Restated on 2026-12-22 for #8, which removes direct corners from the population (see "Direct corners" under Phase 3).
- Before the restatement (direct corners included): phase2 logreg log loss 0.2913, Brier 0.0829; StatsBomb xG 0.2633, 0.0750.
- Commands: `joblock.py run -- .venv/bin/python -m src.train`, then `joblock.py run -- .venv/bin/python -m src.evaluate`
- Population: shots other than penalties and direct corners (`shot_type` Corner). Split grouped by `match_id` (seed 42): train 79541 shots / 3168 matches, test 20141 shots / 792 matches (20.0% of matches). The split is committed as `data/processed/split.parquet`, so existing matches keep their fold if the dataset grows (new matches are assigned by a hash of `match_id`, so some can join the test set).
- Model: standardised logistic regression on `distance_m` and `angle_rad`, no resampling or class weights. Standardised coefficients: distance_m -0.5784, angle_rad +0.3558, intercept -2.4629 (farther lowers xG, wider angle raises it).
- Constant baseline: goal rate on the train fold applied to every test shot. StatsBomb xG (`sb_xg`) is a benchmark only, never a feature.

### Test-fold metrics

| model | log_loss | brier | auc | mean_pred | goal_rate |
|---|---|---|---|---|---|
| constant (train goal rate) | 0.3281 | 0.0911 | 0.500 | 0.103 | 0.101 |
| phase2 logreg | 0.2907 | 0.0828 | 0.745 | 0.103 | 0.101 |
| StatsBomb xG | 0.2621 | 0.0748 | 0.811 | 0.096 | 0.101 |

- Gap to StatsBomb xG, log loss: +0.0286 (logreg worse).
- Gap to StatsBomb xG, Brier: +0.0079 (logreg worse).

![Phase 2 reliability](figures/phase2_reliability.png)

Reliability (decile bins, test fold):
- Below about 0.2, both curves are within about 0.03 of the diagonal.
- In its top decile the logreg slightly overpredicts (about 0.32 predicted vs 0.30 observed).
- StatsBomb's top bin reaches about 0.40 predicted vs 0.42 observed, so it separates high-xG chances better. Decile bins compress the upper range.

Hand-written (not script output): the dates, the before-restatement scores (from the previous version of this entry), the share of matches in the test fold, and the reliability commentary (read from the figure). The table rows (a subset of the printed table), gaps, counts and coefficients are pasted from `src.train` / `src.evaluate` output.

Data: StatsBomb open data (https://github.com/hudl/open-data).

## Phase 3 — Context features

- Date: 2026-12-22. Restated on 2026-12-22 for #8, which removes direct corners from the population.
- Before the restatement (direct corners included): phase3 logreg log loss 0.2704, Brier 0.0772; StatsBomb xG 0.2633, 0.0750.
- Commands, each through `joblock.py run --`: `.venv/bin/python -m src.shots` (rebuilds `shots.parquet` with the new columns), `-m src.train`, `-m src.evaluate` (the restatement reran the last two; `shots.parquet` is unchanged)
- Population, split and regularisation are as in Phase 2: shots other than penalties and direct corners, train 79541 shots / 3168 matches, test 20141 shots / 792 matches, no resampling or class weights.
- Model: logistic regression (C=1) on standardised `distance_m` and `angle_rad`, one-hot categories (those with fewer than 100 training shots share one column) and 0/1 flags.

### Direct corners

Shots with `shot_type` Corner are excluded from every model and from the StatsBomb benchmark. `shots.parquet` still holds them; `model_frame` drops them.

- Why: the whole table has 33 Corner shots in 3960 matches, 18 of them goals (54.5%), each with a StatsBomb xG of at most 0.0002. A direct corner appears to be logged as a shot mainly when it goes in or nearly does, so the category carries information about the result (an inference; StatsBomb's logging rule was not checked).
- What changed: 24 training shots and 9 test shots (3 of them goals) left the population. No match was lost and no match changed fold.
- StatsBomb's scores improved the most (log loss 0.2633 to 0.2621), since it had given the test-fold corner goals almost no chance. Phase 3 moved less (0.2704 to 0.2702), so its log loss gap to StatsBomb widened from +0.0071 to +0.0080. The Brier gap stayed at +0.0023.
- Kick Off shots stay in: there is no evidence that they are selected by outcome.

### Features

Intended to be only what is known when the ball is struck; the lob label is a possible exception (see the coefficient notes).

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
| constant (train goal rate) | 0.3281 | 0.0911 | 0.500 | 0.103 | 0.101 |
| phase2 logreg | 0.2907 | 0.0828 | 0.745 | 0.103 | 0.101 |
| phase3 logreg | 0.2702 | 0.0771 | 0.794 | 0.102 | 0.101 |
| StatsBomb xG | 0.2621 | 0.0748 | 0.811 | 0.096 | 0.101 |

Gap to StatsBomb xG (model minus benchmark; positive means worse):

| model | log_loss_gap | brier_gap |
|---|---|---|
| constant (train goal rate) | +0.0660 | +0.0163 |
| phase2 logreg | +0.0286 | +0.0079 |
| phase3 logreg | +0.0080 | +0.0023 |

`test shots=20141 test matches=792 train shots=79541 train matches=3168`

- Gain over Phase 2: log loss 0.2907 to 0.2702 (-0.0205), Brier 0.0828 to 0.0771 (-0.0057).
- The gap to StatsBomb xG fell from +0.0286 to +0.0080 in log loss and from +0.0079 to +0.0023 in Brier. StatsBomb is still ahead on both.

### Coefficients

```
phase3_logreg: coef={'distance_m': -0.8361, 'angle_rad': 0.4682, 'body_part_Head': -0.8127, 'body_part_Left Foot': 0.1235, 'body_part_Other': -0.5859, 'body_part_Right Foot': 0.1635, 'technique_Backheel': -1.2746, 'technique_Diving Header': 0.5964, 'technique_Half Volley': -0.3611, 'technique_Lob': 1.2281, 'technique_Normal': 0.1521, 'technique_Overhead Kick': -0.9657, 'technique_Volley': -0.4868, 'shot_type_Free Kick': -0.0933, 'shot_type_Open Play': -1.018, 'shot_type_infrequent_sklearn': -0.0002, 'play_pattern_From Corner': -0.5684, 'play_pattern_From Counter': 0.0977, 'play_pattern_From Free Kick': -0.177, 'play_pattern_From Goal Kick': -0.0085, 'play_pattern_From Keeper': -0.1767, 'play_pattern_From Kick Off': -0.1666, 'play_pattern_From Throw In': -0.1458, 'play_pattern_Other': 0.099, 'play_pattern_Regular Play': -0.0652, 'assist_type_cross': -0.4428, 'assist_type_cutback': -0.5288, 'assist_type_none': -0.2924, 'assist_type_other': -0.3781, 'assist_type_through_ball': 0.5306, 'first_time': 0.0982, 'under_pressure': -0.0812, 'one_on_one': 0.3954, 'open_goal': 1.1459, 'aerial_won': -0.4876, 'redirect': -0.1576, 'follows_dribble': 0.0644} intercept=-1.1592
```

Largest by size:

| feature | coefficient |
|---|---|
| technique_Backheel | -1.2746 |
| technique_Lob | +1.2281 |
| open_goal | +1.1459 |
| shot_type_Open Play | -1.0180 |
| technique_Overhead Kick | -0.9657 |
| distance_m | -0.8361 |

- One-hot columns keep every category, so read a category against the others in its group, not as an effect on its own. `shot_type_Open Play` and `shot_type_Free Kick` both changed a lot from the earlier fit, as did the intercept (-0.5969 to -1.1592), but the difference between the two shot types barely moved.
- `shot_type_infrequent_sklearn` now holds only Kick Off shots (1 training shot, not a goal; 2 in the test fold, no goals). Its coefficient is about zero (-0.0002) and says nothing about kick-off shots.
- `distance_m` (-0.8361) and `angle_rad` (+0.4682) are per standard deviation, so they are not on the same scale as the 0/1 columns.
- `follows_dribble` fell from +0.3846 to +0.0644. Only 51 training shots carry it, and removing the corners shifts it this much, so treat the value as weakly determined.
- `technique_Lob`: non-penalty lobs score 25.6% against a mean StatsBomb xG of 14.5%, so the label may be partly applied with hindsight; this is a suspicion, not shown.

![Phase 3 reliability](figures/phase3_reliability.png)

Reliability (decile bins, test fold):
- The Phase 3 curve stays within about 0.02 of the diagonal in every bin.
- Its top bin is about 0.39 predicted vs 0.39 observed. Phase 2 reached only about 0.32 predicted, so Phase 3 separates high-xG chances much better, over a range close to StatsBomb's.

Hand-written (not script output): the dates, the before-restatement scores and earlier gap, coefficient and intercept values (from the previous version of this entry), the gain, gap-change and removed-shot lines (differences of script values), the choice of largest coefficients, the Corner counts, goal rate, StatsBomb xG ceiling and test-fold goals, the Kick Off membership and counts, the `follows_dribble` training count, and the lob goal rate and mean xG (all one-off checks), and the reliability commentary (read from the figure). The two tables, the test/train counts line and the coefficient line are pasted from `src.evaluate` / `src.train` output.

Data: StatsBomb open data (https://github.com/hudl/open-data).
