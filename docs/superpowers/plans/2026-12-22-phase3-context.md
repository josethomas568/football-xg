# Phase 3 — Context Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add shot context and assist type to the logistic regression, and measure the gain over Phase 2 on the same test matches.

**Architecture:** `src/shots.py` gains the pre-shot flags and an `assist_type` column, looked up from the key pass while each match's events are already in memory. `src/train.py` fits a second pipeline that one-hot encodes the categories next to the Phase 2 geometry. `src/evaluate.py` scores every saved model on the committed split.

**Tech Stack:** Python 3.11, pandas, scikit-learn 1.9.1, matplotlib, joblib, pytest.

**Spec:** `docs/PLAN.md` (Phase 3), `CLAUDE.md`, issues #7 and #2.

## Global Constraints

- Features may use only what is known when the ball is struck. Never use as features: `sb_xg`, `outcome`, `end_x/y/z`, the shot fields `deflected`, `saved_to_post`, `saved_off_target`, or the pass fields `goal_assist` and `shot_assist`. `goal_assist` is only set when the shot was scored.
- Model population is `~is_penalty` (99,715 shots). No resampling, no class weights.
- `data/processed/split.parquet` is committed and must not change: 3,168 train and 792 test matches.
- Selection metrics are log loss and Brier. AUC is reported only. `SEED = 42`.
- Real runs go through `python3 ~/.claude/kit/joblock.py run -- <cmd>`. If the 4 GB RAM guard refuses, report BLOCKED. Never bypass it.
- Hold one match's events in memory at a time. `src/train.py` never loads `freeze_frame`.
- Every number in `reports/` is printed by a script in `src/`, or named as hand-written. Credit StatsBomb.

## Review Focus

1. **Outcome leakage through the key pass:** a pass with `goal_assist: true` must give the same `assist_type` as the same pass with `shot_assist: true`. Pinned by `test_assist_type_ignores_outcome_flags` (Task 1).
2. **Passes with several flags** (158 of about 7,200 sampled key passes): the result must be deterministic. Pinned by `test_assist_type_precedence` (Task 1).
3. **Key pass id with no matching pass event:** `"other"` plus no crash, not `"none"`. Pinned by `test_assist_type_missing_pass` (Task 1).
4. **Categories unseen in training:** predictions must be finite, not an error. Pinned by `test_context_model_handles_unseen_category` (Task 2).
5. **Phase 2 drift:** the Phase 2 model must still score 0.2913 / 0.0829 after the rebuild. Checked in Task 3, step 4.

---

### Task 1: Flags and assist type (`src/shots.py`)

**Files:**
- Modify: `src/shots.py`, `tests/test_shots.py`

**Interfaces:**
- Produces:
  - `assist_type(key_pass_id: str | None, passes: dict[str, dict]) -> str`, where `passes` maps event id to that event's `pass` object. The first match wins:
    1. no `key_pass_id` → `"none"`
    2. id not in `passes` → `"other"`
    3. `through_ball` true, or `technique.name == "Through Ball"` → `"through_ball"`
    4. `cut_back` true → `"cutback"`
    5. `cross` true → `"cross"`
    6. anything else → `"other"`
  - New columns appended to `COLUMNS`: bools `one_on_one`, `open_goal`, `aerial_won`, `redirect`, `follows_dribble` (missing → `False`), and str `assist_type`.
  - `shots_from_events` keeps its signature and builds `passes` from the events it is given.

- [ ] **Step 1: Write the failing tests:**
  - `test_assist_type_precedence`: one case per rule above, plus `cross` + `cut_back` → `"cutback"` and `cross` + `through_ball` → `"through_ball"`.
  - `test_assist_type_missing_pass`: unknown id → `"other"`; `None` → `"none"`.
  - `test_assist_type_ignores_outcome_flags`: as in Review Focus 1.
  - `test_shot_flags`: a shot with `one_on_one: true` only → that column is `True` and the other four are `False`.
  - `test_assist_joined_from_events`: a Pass event with `cross: true` and a Shot whose `key_pass_id` is that pass → `assist_type == "cross"`.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_shots.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement. **Step 4:** Run the full suite; all pass.
- [ ] **Step 5:** Commit: `feat: assist type and pre-shot flags in shots table`.

### Task 2: Context model (`src/train.py`)

**Files:**
- Modify: `src/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: Task 1 columns, `add_geometry`, `load_or_make_split`.
- Produces:
  - `CATEGORICAL = ["body_part", "technique", "shot_type", "play_pattern", "assist_type"]`
  - `FLAGS = ["first_time", "under_pressure", "one_on_one", "open_goal", "aerial_won", "redirect", "follows_dribble"]`
  - `CONTEXT_FEATURES = BASELINE_FEATURES + CATEGORICAL + FLAGS`
  - `fit_context(train: pd.DataFrame) -> Pipeline`: a `ColumnTransformer` with `StandardScaler` on `BASELINE_FEATURES`, `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)` on `CATEGORICAL`, and `FLAGS` passed through as 0/1. Then `LogisticRegression(C=1.0, max_iter=1000)`.
  - `MODELS: dict[str, tuple[list[str], Callable]] = {"phase2_logreg": (BASELINE_FEATURES, fit_baseline), "phase3_logreg": (CONTEXT_FEATURES, fit_context)}`
  - `load_shots` also reads the `CATEGORICAL` and `FLAGS` columns.
  - `main()` fits every entry in `MODELS`, saves `models/{name}.joblib`, and prints the train and test sizes and each model's coefficients by feature name.

- [ ] **Step 1: Write the failing tests:**
  - `test_context_features_exclude_leaks`: `CONTEXT_FEATURES` shares nothing with `{"sb_xg", "outcome", "is_goal", "end_x", "end_y", "end_z", "deflected", "goal_assist", "shot_assist", "key_pass_id"}`.
  - `test_context_model_learns_flag`: seeded synthetic data where `open_goal` raises the goal rate at the same location → higher predicted p with the flag on.
  - `test_context_model_handles_unseen_category`: predict with `technique="Scorpion"` → finite p in (0, 1).
- [ ] **Step 2:** Run. Expect FAIL. **Step 3:** Implement. **Step 4:** Run the full suite; all pass.
- [ ] **Step 5:** Commit: `feat: context-feature logistic regression`.

### Task 3: Evaluate, rebuild, results entry

**Files:**
- Modify: `src/evaluate.py`, `tests/test_evaluate.py`, `reports/results.md`
- Create: `reports/figures/phase3_reliability.png`

**Interfaces:**
- Consumes: `MODELS`, `MODEL_DIR` (Task 2).
- Produces:
  - `gap_table(scores: dict[str, dict], benchmark: str = "StatsBomb xG") -> str`: markdown with `model`, `log_loss_gap`, `brier_gap` (4 dp, signed, model minus benchmark), leaving out the benchmark row.
  - `main()` scores the constant, every model in `MODELS` and StatsBomb xG, prints `results_table` then `gap_table`, and saves `phase3_reliability.png` with the Phase 2, Phase 3 and StatsBomb curves. It leaves `phase2_reliability.png` alone.

- [ ] **Step 1:** Write the failing test `test_gap_table`: two models and the benchmark → two rows with the right signs and 4 dp.
- [ ] **Step 2:** Implement; run the full suite; all pass. Commit: `feat: score all models and gaps to StatsBomb`.
- [ ] **Step 3: Rebuild and run,** each through the job lock: `src.shots`, `src.train`, `src.evaluate`. Before the rebuild, copy `shots.parquet` to the scratchpad so the old columns can be compared.
- [ ] **Step 4: Sanity checks.** Report any failure as DONE_WITH_CONCERNS:
  - 101,194 rows, and every old column is identical to before the rebuild (compare without loading `freeze_frame` into both frames at once).
  - `split.parquet` is unchanged in `git status`.
  - Phase 2 still scores 0.2913 / 0.0829 and StatsBomb 0.2633 / 0.0750.
  - Phase 3 beats Phase 2 on log loss and Brier, and its `mean_pred` is within 0.01 of the goal rate.
  - Phase 3 does not beat StatsBomb. If it does, suspect a leak and stop.
- [ ] **Step 5: Write** the `## Phase 3 — Context features` entry in `reports/results.md`: features used and left out (with the leakage reason), both tables pasted from the output, the gain over Phase 2, the largest coefficients, the figure, hand-written items named, and the StatsBomb credit. In the Phase 2 entry, correct "the test set stays fixed if the dataset grows" to say that existing matches keep their fold.
- [ ] **Step 6:** Commit: `feat: Phase 3 results`.
