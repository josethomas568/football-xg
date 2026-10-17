# xG model plan

Goal: build a shot-level xG model on StatsBomb open data that comes close to StatsBomb's professional xG on the same held-out shots. "Near pro" = log loss, Brier score and calibration close to StatsBomb xG on held-out matches, with bootstrap intervals on the gap.

Data: StatsBomb open data, https://github.com/hudl/open-data (load with `statsbombpy` or read the JSON). Optional later: Wyscout public dataset (Pappalardo et al., 2019), https://figshare.com/collections/_/4415000, for a transfer test (no freeze frames).

Each phase ends with a short entry in `reports/results.md`: what was built, metrics vs. the previous phase and vs. StatsBomb xG. Stop after each phase for review.

## Phase 1 — Data pipeline
- [ ] `src/load.py`: list all competitions/seasons, download events for every match, cache raw JSON in `data/raw/`.
- [ ] Extract shot events into `data/processed/shots.parquet` with: match_id, competition, season, team, player, minute, x, y, end location, outcome, is_goal, body part, technique, shot type, play pattern, first_time, under_pressure, key pass id, freeze frame (raw), StatsBomb xG.
- [ ] Drop own goals; flag penalties.
- [ ] Print shot counts and goal rate per competition, and how many shots lack a freeze frame.

## Phase 2 — Baseline
- [ ] `src/features.py`: distance to goal centre (m) and goal-mouth angle: `atan2(7.32 * x, x^2 + y^2 - 3.66^2)` with x = distance from goal line, y = lateral offset from centre (m).
- [ ] Logistic regression on distance + angle, non-penalty shots.
- [ ] `src/evaluate.py`: grouped-by-match train/test split; log loss, Brier, AUC; reliability curve; same metrics for StatsBomb xG and a constant goal rate on the test set.

## Phase 3 — Context features
- [ ] Add body part, technique, shot type / play pattern (open play, corner, free kick, counter), first_time, under_pressure.
- [ ] Join the key pass to get assist type (through ball, cross, cutback, none).
- [ ] Refit logistic regression; record the gain over Phase 2.

## Phase 4 — Freeze-frame features
- [ ] Defenders inside the triangle from ball to both posts.
- [ ] Distance to nearest defender.
- [ ] Goalkeeper distance from goal line, and from the line between ball and goal centre.
- [ ] Prefer smooth measures over hard counts where possible (e.g. distance-weighted blocking) so small position changes don't jump predictions.
- [ ] Decide and document handling of shots without a freeze frame.

## Phase 5 — Gradient boosting + calibration
- [ ] LightGBM on all features, monotonic constraints where the direction is known (xG decreasing in distance).
- [ ] Tune with grouped CV on log loss.
- [ ] Calibrate on a held-out fold (isotonic vs. Platt; keep the better one) and plot reliability.

## Phase 6 — Benchmark and explain
- [ ] Results table: log loss, Brier, AUC for every phase vs. StatsBomb xG, with bootstrap (resample test matches) 95% intervals on the gap.
- [ ] Hold out one whole competition and report transfer performance.
- [ ] Per-competition metrics.
- [ ] Team and player season xG totals vs. StatsBomb's.
- [ ] SHAP summary; list the shot types with the largest disagreement vs. StatsBomb xG.
- [ ] Figures: calibration curves, shot maps coloured by xG (`mplsoccer`).

## Later (separate plans)
- Post-shot xG (goalkeeper shot-stopping), finishing skill with Bayesian shrinkage, xA, xT and VAEP (`socceraction`), Dixon-Coles match model.
- Portfolio case study page and an interactive "place a shot" demo.
