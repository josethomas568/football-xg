# Phase 2 — Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fit a distance + angle logistic regression on non-penalty shots, and score it on held-out matches against StatsBomb xG and a constant goal rate.

**Architecture:** `src/features.py` turns StatsBomb coordinates into metres and computes the distance and goal-mouth angle. `src/evaluate.py` owns a fixed match-grouped train/test split, which is saved once to disk so every later phase scores the same test matches. It also owns the metrics and the reliability curve. `src/train.py` builds the modelling frame, fits the model and saves it. A final task runs everything end to end and writes the Phase 2 entry in `reports/results.md`.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn 1.9.1, matplotlib 3.11.2, joblib (ships with scikit-learn), pytest.

**Spec:** `docs/PLAN.md` (Phase 2) and `CLAUDE.md` (standing rules). Data notes: issue #2.

## Global Constraints

- Input: `data/processed/shots.parquet` from Phase 1, with columns `shot_id, match_id, x, y, is_goal, is_penalty, is_shootout, sb_xg, …`. Read only the columns you need, because the machine has about 3.5 GB of RAM free. The `freeze_frame` column is large, so never load it here.
- Pitch: StatsBomb is 120 x 80. Convert to metres on a 105 x 68 pitch: `x_m = x * 105/120`, `y_m = y * 68/80`. Goal centre (105, 34) m. Goal width 7.32 m, half-width 3.66 m.
- Clip `x` to at most 120 before converting. Phase 1 data has `x` up to 120.5 (issue #2).
- Angle formula, verbatim from the spec: `atan2(7.32 * dx, dx**2 + dy**2 - 3.66**2)`, with `dx = 105 - x_m` (distance from the goal line, ≥ 0) and `dy = y_m - 34` (lateral offset). The result is in radians, in [0, π].
- Model population: `~is_penalty`. Shoot-out shots are a subset of penalties, so they are dropped too: 99,715 shots.
- Split: grouped by `match_id`, test = 20% of matches, `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`. It is saved to `data/processed/split.parquet` (`match_id`, `fold` ∈ {"train", "test"}) and reused unchanged by every later phase.
- Never use `sb_xg` as a feature. It is a benchmark only.
- No resampling and no class weights.
- Model selection metrics are log loss and Brier. AUC is reported but never used to choose.
- Seeds fixed (`SEED = 42`). Every number in `reports/` comes from `python -m src.train` then `python -m src.evaluate`.
- Fitting and evaluation run through `~/.claude/kit/joblock.py run -- <cmd>`. If the job lock refuses (RAM floor of 4 GB), report BLOCKED. Never bypass it.
- Anything published credits StatsBomb.

## Review Focus

1. **Shots on or behind the goal line** (`x` ≥ 120): the distance must be ≥ 0. The angle must be π between the posts and 0 outside them, never NaN or negative. Pinned by `test_goal_line_and_behind` (Task 1).
2. **Left/right symmetry**: a shot at y = 30 and one at y = 50 must get the same features. Pinned by `test_symmetry` (Task 1).
3. **Split leakage / drift**: no match may appear in both folds. A rerun must reproduce the same split from disk rather than re-randomise it, and new matches (if the data ever grows) must not reshuffle existing ones. Pinned by `test_split_grouped_and_persistent` (Task 2).
4. **Benchmark probabilities at 0 or 1**: log loss must stay finite. Pinned by `test_metrics_finite_at_extremes` (Task 2).
5. **Penalties leaking into the model frame**: they would inflate the goal rate and distort calibration. Pinned by `test_model_frame_drops_penalties` (Task 3).

---

### Task 1: Shot geometry (`src/features.py`)

**Files:**
- Create: `src/features.py`, `tests/test_features.py`

**Interfaces:**
- Produces:
  - Constants `PITCH_X = 105.0`, `PITCH_Y = 68.0`, `GOAL_WIDTH = 7.32`.
  - `to_metres(x: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]`. It clips `x` to ≤ 120, then scales.
  - `add_geometry(df: pd.DataFrame) -> pd.DataFrame`. It returns a copy with new float columns `distance_m` (Euclidean distance from the ball to the goal centre) and `angle_rad` (spec formula). It needs only the `x` and `y` columns.

- [ ] **Step 1: Write the failing tests** in `tests/test_features.py` (`pytest.approx`, abs=1e-6 unless noted):
  - `test_penalty_spot`: (108, 40) → `distance_m == 10.5`, `angle_rad == 2*atan(3.66/10.5)` (≈ 0.6706).
  - `test_goal_line_and_behind`: (120, 40) → distance 0, angle π. (120, 30) → angle 0. (120.5, 40) gives the same values as (120, 40). No NaN in any output.
  - `test_symmetry`: (100, 30) and (100, 50) give equal distance and angle.
  - `test_angle_decreases_with_distance`: along y = 40, at x = 115, 105, 90, 70, the angle is strictly decreasing and the distance strictly increasing.
  - `test_to_metres_corners`: (0, 0) → (0, 0); (120, 80) → (105, 68).
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_features.py -v`. Expect FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement** per Interfaces, vectorised with numpy.
- [ ] **Step 4: Run** `.venv/bin/pytest -v`. Expect all passed.
- [ ] **Step 5: Commit** with message `feat: shot distance and goal-mouth angle features`.

### Task 2: Split and metrics (`src/evaluate.py`, library part)

**Files:**
- Create: `src/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `SEED = 42`, `SPLIT_PATH = Path("data/processed/split.parquet")`.
  - `make_split(match_ids: Iterable[int], test_size: float = 0.2, seed: int = SEED) -> pd.DataFrame` returns columns `match_id`, `fold`, one row per unique match id, sorted by `match_id`. It uses `GroupShuffleSplit` on the sorted unique ids.
  - `load_or_make_split(match_ids, path: Path = SPLIT_PATH) -> pd.DataFrame`:
    - If `path` exists, read it.
    - Any match id not in the file is assigned by a deterministic hash: `fold = "test"` if `zlib.crc32(str(match_id).encode()) % 5 == 0`, otherwise `"train"`. The extended split is written back.
    - Otherwise call `make_split` and write the result.
  - `score(y: array-like of 0/1, p: array-like) -> dict[str, float]` returns keys `log_loss`, `brier`, `auc`, `mean_pred`, `goal_rate`. Clip `p` to [1e-6, 1 − 1e-6] for the log loss.
  - `reliability(y, p, n_bins: int = 10) -> pd.DataFrame` returns columns `bin`, `mean_pred`, `obs_rate`, `n`, using quantile bins (`pd.qcut(..., duplicates="drop")`).

- [ ] **Step 1: Write the failing tests**:
  - `test_split_grouped_and_persistent`:
    - `make_split(range(100))` gives 20 test ids, and the folds are disjoint.
    - Calling it twice gives equal frames.
    - `load_or_make_split(range(100), tmp_path/"s.parquet")` writes the file. Calling it again with `range(105)` keeps the first 100 assignments identical and adds 5 rows.
  - `test_score_known_values`: `y=[0,1]`, `p=[0.25,0.75]` gives `brier == 0.0625`, `log_loss == -log(0.75)`, `auc == 1.0`.
  - `test_metrics_finite_at_extremes`: `p=[0.0, 1.0]`, `y=[1, 0]` gives a finite `log_loss`.
  - `test_reliability_bins`: 1,000 synthetic rows with `p` uniform and `y ~ Bernoulli(p)` (seeded), `n_bins=10`. Expect 10 rows, `n` summing to 1,000, and `|mean_pred − obs_rate| < 0.1` in every bin.
- [ ] **Step 2: Run.** Expect FAIL. **Step 3: Implement.** **Step 4: Run** the full suite, all passing.
- [ ] **Step 5: Commit** with message `feat: grouped persistent split, scoring and reliability`.

### Task 3: Baseline model (`src/train.py`)

**Files:**
- Create: `src/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `add_geometry` (Task 1), `load_or_make_split`, `SEED` (Task 2), `SHOTS_PATH` from `src.shots`.
- Produces:
  - `BASELINE_FEATURES = ["distance_m", "angle_rad"]`.
  - `MODEL_DIR = Path("models")`.
  - `load_shots(path=SHOTS_PATH) -> pd.DataFrame` reads only `shot_id, match_id, competition, x, y, is_goal, is_penalty, sb_xg`.
  - `model_frame(shots: pd.DataFrame) -> pd.DataFrame` drops penalties (`~is_penalty`), applies `add_geometry`, and merges in `fold` from `load_or_make_split(shots.match_id)`.
  - `fit_baseline(train: pd.DataFrame) -> sklearn Pipeline` is `make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))` fitted on `BASELINE_FEATURES`. There is no `class_weight`.
  - `main()` builds the frame, fits on `fold == "train"`, and saves `models/phase2_logreg.joblib` with `joblib.dump`. It prints the train size, test size and coefficients.

- [ ] **Step 1: Write the failing tests** (use `monkeypatch`/`tmp_path` so that the split file goes to `tmp_path`):
  - `test_model_frame_drops_penalties`: 4 shots, 1 of them a penalty and 1 a shoot-out penalty. Expect 2 rows, no `is_penalty` True, and the `fold` column present.
  - `test_fit_baseline_monotone`: synthetic 2,000 shots where goal probability falls with distance (seeded). Predicted p at 6 m is greater than at 25 m, on the centre line.
  - `test_no_benchmark_leak`: `"sb_xg" not in BASELINE_FEATURES`, and the fitted pipeline's `n_features_in_ == 2`.
- [ ] **Step 2: Run.** Expect FAIL. **Step 3: Implement.** **Step 4: Run** the full suite, all passing.
- [ ] **Step 5: Commit** with message `feat: distance+angle logistic baseline`.

### Task 4: Evaluate, figure, results entry

**Files:**
- Modify: `src/evaluate.py` (add `main()`), `tests/test_evaluate.py` (one test for the table helper)
- Create: `reports/figures/phase2_reliability.png`, plus the Phase 2 entry in `reports/results.md`

**Interfaces:**
- Consumes: `model_frame`, `load_shots`, `BASELINE_FEATURES` (Task 3), plus `score` and `reliability` (Task 2).
- Produces:
  - `results_table(rows: dict[str, dict]) -> str` builds a markdown table: column `model` plus `log_loss`, `brier` (4 dp) and `auc`, `mean_pred`, `goal_rate` (3 dp). It is ordered as given.
  - `main()`:
    - Loads the model and scores the test fold for three predictors: `"constant (train goal rate)"`, `"phase2 logreg"` and `"StatsBomb xG"` (`sb_xg`).
    - Prints `results_table`, plus the test shot and match counts.
    - Saves the reliability plot.

- [ ] **Step 1: Write the failing test** `test_results_table_format`. Two rows in give a header plus 2 data rows, and values are formatted to the right decimal places.
- [ ] **Step 2: Run** it and confirm it fails, then **Step 3: Implement** `results_table` and `main()`.
  - The plot is exempt from test-first.
  - Use one axes: predicted vs observed, with a dashed diagonal for perfect calibration, one line with markers per predictor (logreg and StatsBomb xG), and the constant shown as a single point.
  - Label the axes "Predicted xG" and "Observed goal rate", give it a legend, and use a 6x6 in figure at 150 dpi.
  - Credit "Data: StatsBomb open data" in a figure footnote.
- [ ] **Step 4: Run** `.venv/bin/pytest -v` and confirm everything passes.
- [ ] **Step 5: Run the pipeline.**
  - Check `python3 ~/.claude/kit/joblock.py status`.
  - Run `joblock.py run -- .venv/bin/python -m src.train`.
  - Run `joblock.py run -- .venv/bin/python -m src.evaluate`.
  - If the lock refuses, stop with BLOCKED.
  - Sanity checks:
    - The test fold has about 20% of matches.
    - The logreg log loss is below the constant's.
    - StatsBomb xG beats the logreg on log loss.
    - The logreg `mean_pred` is within 0.01 of the test `goal_rate`.
- [ ] **Step 6: Write** the `## Phase 2 — Baseline` entry in `reports/results.md`:
  - Date and the commands used.
  - Population: non-penalty shots, plus train and test shot and match counts.
  - The metrics table pasted from the `src.evaluate` output.
  - The figure link.
  - The gap to StatsBomb xG in log loss and Brier, one line each.
  - Two or three lines on what the reliability curve shows.
  - Footer crediting StatsBomb.
  - Name any hand-written numbers.
- [ ] **Step 7: Commit** `src/evaluate.py`, `tests/test_evaluate.py`, `reports/results.md` and `reports/figures/phase2_reliability.png` with message `feat: Phase 2 baseline evaluation and results`. Do not commit `split.parquet` or the model, since both are gitignored.
