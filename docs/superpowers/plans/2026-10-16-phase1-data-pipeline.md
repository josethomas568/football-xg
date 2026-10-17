# Phase 1 — Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Download all StatsBomb open data to `data/raw/`, extract every shot into `data/processed/shots.parquet`, and print a per-competition summary.

**Architecture:** `src/load.py` mirrors the open-data repo's JSON files (competitions → matches → events) into `data/raw/` with a skip-if-cached, atomic-write downloader. `src/shots.py` reads cached event files one match at a time, keeps Shot events, flattens them to rows and writes Parquet. `src/shots.py` also owns the summary printout. No network in tests; tests use tiny hand-written JSON fixtures.

**Tech Stack:** Python 3.11, stdlib `urllib` + `concurrent.futures` for downloads, pandas + pyarrow for Parquet, pytest.

**Spec:** `docs/PLAN.md` (Phase 1) and `CLAUDE.md` (standing rules). Ticket: #1.

## Global Constraints

- Python 3.11+; venv at `.venv` (`python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt`).
- Raw data in `data/raw/` (gitignored), mirroring the repo layout: `competitions.json`, `matches/{competition_id}/{season_id}.json`, `events/{match_id}.json`.
- Base URL: `https://raw.githubusercontent.com/hudl/open-data/master/data` (verified 200 on 2026-10-16).
- Processed output: `data/processed/shots.parquet`, one row per shot.
- Own goals are dropped; penalties are flagged, not dropped.
- `shot_statsbomb_xg` is stored as the benchmark column `sb_xg`; it is never a feature.
- At most 6 worker threads. Keep peak RAM low (machine has ~3 GB free): never hold all events in memory, process one match file at a time.
- The full download runs through `~/.claude/kit/joblock.py run -- <cmd>`; check `joblock.py status` first.
- Imports as a package: `src/__init__.py` exists, `pytest.ini` sets `pythonpath = .`, scripts run as `python -m src.load` / `python -m src.shots`.

## Review Focus

1. **Interrupted download** — killing the pull mid-file must not leave a truncated JSON that a rerun treats as cached. Pinned by `test_cache_json_atomic_on_failure` (Task 1).
2. **Missing / 404 event file** — one bad match must not abort a 3,500-match pull; it is logged and skipped, and the final count reports failures. Pinned by `test_download_all_continues_after_failure` (Task 1).
3. **Penalty shoot-outs** — period 5 shots have `shot.type == "Penalty"` but are not match goals; they must be flagged separately so later phases can drop them. Pinned by `test_shootout_flagged` (Task 2).
4. **Shots with no freeze frame / no end z / no key pass** — must become nulls, not crashes or empty strings. Pinned by `test_optional_fields_null` (Task 2).
5. **Same match listed in two seasons or a rerun** — duplicate shot rows would leak across train/test later. Pinned by `test_build_shots_table_dedupes` (Task 2).

---

### Task 1: Raw downloader (`src/load.py`)

**Files:**
- Create: `src/__init__.py` (empty), `pytest.ini`, `src/load.py`, `tests/test_load.py`

**Interfaces:**
- Produces:
  - `BASE_URL: str` (value above), `RAW_DIR: Path = Path("data/raw")`
  - `fetch_json(url: str) -> Any` — GET + `json.loads`; raises on HTTP error.
  - `cache_json(rel_path: str, raw_dir: Path = RAW_DIR, base_url: str = BASE_URL) -> Any` — returns parsed JSON; reads `raw_dir/rel_path` if it exists, else fetches `f"{base_url}/{rel_path}"`, writes to a temp file in the same dir and `os.replace`s it into place.
  - `download_all(raw_dir: Path = RAW_DIR, base_url: str = BASE_URL, workers: int = 6) -> tuple[list[int], list[int]]` — fetches `competitions.json`, every `matches/{cid}/{sid}.json`, then every `events/{match_id}.json` with a `ThreadPoolExecutor(max_workers=workers)`; returns `(ok_match_ids, failed_match_ids)`, sorted. Failures are logged with `logging.warning` and do not raise.
  - `main()` — runs `download_all`, prints `"{n_ok} matches cached, {n_failed} failed"`; `if __name__ == "__main__": main()`.

Tests monkeypatch `src.load.fetch_json` to serve a dict keyed by URL; no network.

- [ ] **Step 1: Write the failing tests** in `tests/test_load.py`:
  - `test_cache_json_fetches_then_reads_cache` — first call fetches and writes `tmp_path/"competitions.json"`; second call returns same value with the fake fetch now raising (proves cache hit).
  - `test_cache_json_atomic_on_failure` — fake fetch raises; assert `cache_json` raises and `tmp_path` contains no `.json` files for that path (and no leftover temp files).
  - `test_download_all_walks_tree` — fake tree: 1 competition (cid 43, sid 106) with 2 matches (1, 2); assert returns `([1, 2], [])` and files `matches/43/106.json`, `events/1.json`, `events/2.json` exist.
  - `test_download_all_continues_after_failure` — events for match 2 raise `urllib.error.HTTPError(..., 404, ...)`; assert returns `([1], [2])`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_load.py -v` — expect FAIL (`ModuleNotFoundError: src.load`).
- [ ] **Step 3: Implement** `src/load.py` per Interfaces. Use `tempfile.NamedTemporaryFile(dir=target.parent, delete=False)` + `os.replace`; clean the temp file in `finally` on failure.
- [ ] **Step 4: Run** `.venv/bin/pytest tests/test_load.py -v` — expect 4 passed.
- [ ] **Step 5: Commit** `git add src/__init__.py src/load.py tests/test_load.py pytest.ini && git commit -m "feat: raw StatsBomb downloader with atomic cache"`

### Task 2: Shot extraction (`src/shots.py`)

**Files:**
- Create: `src/shots.py`, `tests/test_shots.py`, `tests/fixtures/` (small JSON written inline by the tests is fine instead)
- Modify: `CLAUDE.md` layout block — add `src/shots.py        extract shots.parquet + summary`

**Interfaces:**
- Consumes: raw layout from Task 1 (`competitions.json`, `matches/...`, `events/...`); `RAW_DIR` from `src.load`.
- Produces:
  - `SHOTS_PATH: Path = Path("data/processed/shots.parquet")`
  - `shots_from_events(events: list[dict], match: dict) -> list[dict]` — `match` is one entry from a matches file. Keeps only `type.name == "Shot"`. Own-goal events (`"Own Goal For"`, `"Own Goal Against"`) are never shots and must not appear. One dict per shot with exactly these keys:

    | column | source |
    |---|---|
    | `shot_id` | `id` |
    | `match_id` | `match["match_id"]` |
    | `competition` | `match["competition"]["competition_name"]` |
    | `season` | `match["season"]["season_name"]` |
    | `team`, `player` | `team.name`, `player.name` |
    | `period`, `minute`, `second` | same |
    | `x`, `y` | `location[0]`, `location[1]` |
    | `end_x`, `end_y`, `end_z` | `shot.end_location[0..2]`; `end_z` None when length 2 |
    | `outcome` | `shot.outcome.name` |
    | `is_goal` | `outcome == "Goal"` |
    | `body_part`, `technique`, `shot_type` | `shot.body_part.name`, `shot.technique.name`, `shot.type.name` |
    | `play_pattern` | `play_pattern.name` |
    | `first_time`, `under_pressure` | `shot.first_time`, top-level `under_pressure`; missing → `False` |
    | `key_pass_id` | `shot.key_pass_id` or None |
    | `freeze_frame` | `json.dumps(shot.freeze_frame)` or None when absent |
    | `sb_xg` | `shot.statsbomb_xg` |
    | `is_penalty` | `shot_type == "Penalty"` |
    | `is_shootout` | `period == 5` |

  - `build_shots_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame` — iterates every matches file, loads each cached `events/{match_id}.json` one at a time (skip with a warning if missing), concatenates rows, drops duplicate `shot_id`, sorts by `match_id, period, minute, second`.
  - `summarize(df: pd.DataFrame) -> pd.DataFrame` — Task 3.
  - `main()` — builds table, writes `SHOTS_PATH` (mkdir parents), prints `summarize(...)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_shots.py`, using a fixture event list built from the real shape (copy the structure of the sample in this plan's Review notes: `location`, `shot.end_location` with 3 values, `shot.freeze_frame` list of `{location, player, position, teammate}`):
  - `test_only_shots_kept` — events = [Pass, Shot, Own Goal For, Own Goal Against]; assert 1 row.
  - `test_row_columns_and_values` — assert key set equals the table above, `x == 92.4`, `end_z == 0.8`, `sb_xg == 0.024542088`, `is_goal is False`, `json.loads(row["freeze_frame"])[0]["teammate"] is False`.
  - `test_optional_fields_null` — shot with 2-value `end_location`, no `freeze_frame`, no `key_pass_id`, no `first_time`, no `under_pressure`; assert `end_z is None`, `freeze_frame is None`, `key_pass_id is None`, `first_time is False`, `under_pressure is False`.
  - `test_penalty_flagged` — `shot.type.name == "Penalty"`, period 2 → `is_penalty True`, `is_shootout False`.
  - `test_shootout_flagged` — penalty in period 5 → `is_penalty True`, `is_shootout True`.
  - `test_build_shots_table_dedupes` — write a raw tree in `tmp_path` where match 1 is listed in two matches files; assert `len(df)` equals the shots in match 1 once and `df["shot_id"].is_unique`.
- [ ] **Step 2: Run** `.venv/bin/pytest tests/test_shots.py -v` — expect FAIL.
- [ ] **Step 3: Implement** `shots_from_events`, `build_shots_table`, `main` per Interfaces.
- [ ] **Step 4: Run** `.venv/bin/pytest -v` — expect all passed.
- [ ] **Step 5: Commit** `git add src/shots.py tests/test_shots.py CLAUDE.md && git commit -m "feat: extract shot events to parquet"`

### Task 3: Summary, full run, results entry

**Files:**
- Modify: `src/shots.py`, `tests/test_shots.py`
- Create: `reports/results.md`

**Interfaces:**
- Produces: `summarize(df: pd.DataFrame) -> pd.DataFrame` — one row per `competition` (sorted by `shots` desc) plus a final `"ALL"` row, columns: `shots`, `goals`, `goal_rate` (goals/shots, 3 dp), `penalties`, `shootout`, `no_freeze_frame` (count of null `freeze_frame`), `no_ff_pct` (1 dp). Counts include all shots (penalties and shoot-outs too); the flags let readers see them.

- [ ] **Step 1: Write the failing test** `test_summarize` — 2 competitions, 5 shots total, 2 goals, 1 null freeze frame; assert `ALL` row `shots == 5`, `goals == 2`, `goal_rate == 0.4`, `no_freeze_frame == 1`, and competition rows sum to the ALL row.
- [ ] **Step 2: Run** it — expect FAIL. **Step 3: Implement.** **Step 4: Run** `.venv/bin/pytest -v` — all pass.
- [ ] **Step 5: Full pull.** `python3 ~/.claude/kit/joblock.py status` must be IDLE, then `python3 ~/.claude/kit/joblock.py run -- .venv/bin/python -m src.load`. Expected: ~3,500 matches cached, failures listed (rerun once to retry failures; cached files are skipped).
- [ ] **Step 6: Build.** `.venv/bin/python -m src.shots` — writes `data/processed/shots.parquet` and prints the summary. Sanity checks (state the numbers in the PR): overall non-penalty goal rate in 0.09–0.13; `sb_xg` null count is 0 or explained; no `shot_id` duplicates.
- [ ] **Step 7: Write `reports/results.md`** with a `## Phase 1 — Data pipeline` entry: date, base URL + commit date of data, matches cached / failed, total shots, the summary table (markdown), freeze-frame coverage, notes on anything surprising. Footer: `Data: StatsBomb open data (https://github.com/hudl/open-data).` No model metrics yet.
- [ ] **Step 8: Commit** `git add src/shots.py tests/test_shots.py reports/results.md && git commit -m "feat: shot summary and Phase 1 results"`, push, open PR referencing #1.

## Review notes

Sample shot event (WC 2022, match 3869685), trimmed:

```json
{"id": "545c2c84-...", "period": 1, "minute": 4, "second": 40, "type": {"name": "Shot"},
 "play_pattern": {"name": "Regular Play"}, "team": {"name": "Argentina"},
 "player": {"name": "Alexis Mac Allister"}, "location": [92.4, 30.0],
 "shot": {"statsbomb_xg": 0.024542088, "end_location": [117.3, 38.3, 0.8],
          "key_pass_id": "b8d55d4b-...", "technique": {"name": "Normal"},
          "body_part": {"name": "Right Foot"}, "type": {"name": "Open Play"},
          "outcome": {"name": "Saved"},
          "freeze_frame": [{"location": [101.0, 48.0], "player": {"id": 6704, "name": "Theo Hernández"},
                            "position": {"name": "Left Back"}, "teammate": false}]}}
```
