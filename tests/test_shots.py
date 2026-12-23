import json

import pandas as pd
import pytest

from src.shots import (
    assist_type, build_shots_table, sanity_checks, shots_from_events, summarize, to_markdown,
)

MATCH = {
    "match_id": 1,
    "competition": {"competition_name": "FIFA World Cup"},
    "season": {"season_name": "2022"},
}


def shot_event(**over):
    ev = {
        "id": "s1", "period": 1, "minute": 4, "second": 40,
        "type": {"name": "Shot"},
        "play_pattern": {"name": "Regular Play"},
        "team": {"name": "Argentina"},
        "player": {"name": "Alexis Mac Allister"},
        "location": [92.4, 30.0],
        "under_pressure": True,
        "shot": {
            "statsbomb_xg": 0.024542088,
            "end_location": [117.3, 38.3, 0.8],
            "key_pass_id": "kp1",
            "first_time": True,
            "technique": {"name": "Normal"},
            "body_part": {"name": "Right Foot"},
            "type": {"name": "Open Play"},
            "outcome": {"name": "Saved"},
            "freeze_frame": [{
                "location": [101.0, 48.0],
                "player": {"id": 6704, "name": "Theo Hernandez"},
                "position": {"name": "Left Back"},
                "teammate": False,
            }],
        },
    }
    ev.update(over)
    return ev


EXPECTED_KEYS = {
    "shot_id", "match_id", "competition", "season", "team", "player", "period",
    "minute", "second", "x", "y", "end_x", "end_y", "end_z", "outcome",
    "is_goal", "body_part", "technique", "shot_type", "play_pattern",
    "first_time", "under_pressure", "key_pass_id", "freeze_frame", "sb_xg",
    "is_penalty", "is_shootout",
    "one_on_one", "open_goal", "aerial_won", "redirect", "follows_dribble",
    "assist_type",
}

FLAGS = ["one_on_one", "open_goal", "aerial_won", "redirect", "follows_dribble"]


def test_only_shots_kept():
    events = [
        {"id": "p", "type": {"name": "Pass"}},
        shot_event(),
        {"id": "o1", "type": {"name": "Own Goal For"}},
        {"id": "o2", "type": {"name": "Own Goal Against"}},
    ]
    rows = shots_from_events(events, MATCH)
    assert len(rows) == 1


def test_row_columns_and_values():
    row = shots_from_events([shot_event()], MATCH)[0]
    assert set(row) == EXPECTED_KEYS
    assert row["x"] == 92.4
    assert row["end_z"] == 0.8
    assert row["sb_xg"] == 0.024542088
    assert row["is_goal"] is False
    assert row["match_id"] == 1
    assert row["competition"] == "FIFA World Cup"
    assert row["season"] == "2022"
    assert row["first_time"] is True and row["under_pressure"] is True
    assert json.loads(row["freeze_frame"])[0]["teammate"] is False


def test_optional_fields_null():
    ev = shot_event()
    del ev["under_pressure"]
    ev["shot"]["end_location"] = [117.3, 38.3]
    for k in ("freeze_frame", "key_pass_id", "first_time"):
        del ev["shot"][k]
    row = shots_from_events([ev], MATCH)[0]
    assert row["end_z"] is None
    assert row["freeze_frame"] is None
    assert row["key_pass_id"] is None
    assert row["first_time"] is False
    assert row["under_pressure"] is False


def test_goal_flag():
    ev = shot_event()
    ev["shot"]["outcome"] = {"name": "Goal"}
    assert shots_from_events([ev], MATCH)[0]["is_goal"] is True


def test_penalty_flagged():
    ev = shot_event(period=2)
    ev["shot"]["type"] = {"name": "Penalty"}
    row = shots_from_events([ev], MATCH)[0]
    assert row["is_penalty"] is True
    assert row["is_shootout"] is False


def test_shootout_flagged():
    ev = shot_event(period=5)
    ev["shot"]["type"] = {"name": "Penalty"}
    row = shots_from_events([ev], MATCH)[0]
    assert row["is_penalty"] is True
    assert row["is_shootout"] is True


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_build_shots_table_dedupes(tmp_path):
    _write(tmp_path / "matches/43/106.json", [MATCH])
    _write(tmp_path / "matches/99/1.json", [MATCH])
    _write(tmp_path / "events/1.json",
           [shot_event(id="a"), shot_event(id="b", minute=2), {"id": "p", "type": {"name": "Pass"}}])
    df = build_shots_table(tmp_path)
    assert len(df) == 2
    assert df["shot_id"].is_unique
    assert list(df["shot_id"]) == ["b", "a"]  # sorted by minute


def test_build_shots_table_skips_missing_events(tmp_path, caplog):
    _write(tmp_path / "matches/43/106.json", [MATCH, {**MATCH, "match_id": 2}])
    _write(tmp_path / "events/1.json", [shot_event()])
    df = build_shots_table(tmp_path)
    assert len(df) == 1


def test_summarize():
    df = pd.DataFrame({
        "competition": ["A", "A", "A", "B", "B"],
        "is_goal": [True, False, False, True, False],
        "is_penalty": [False, True, False, False, False],
        "is_shootout": [False, False, False, False, False],
        "freeze_frame": ["[]", None, "[]", "[]", "[]"],
    })
    out = summarize(df)
    assert list(out.index) == ["A", "B", "ALL"]
    allrow = out.loc["ALL"]
    assert allrow["shots"] == 5
    assert allrow["goals"] == 2
    assert allrow["goal_rate"] == 0.4
    assert allrow["no_freeze_frame"] == 1
    assert allrow["no_ff_pct"] == 20.0
    comp = out.drop("ALL")
    for c in ["shots", "goals", "penalties", "shootout", "no_freeze_frame"]:
        assert comp[c].sum() == allrow[c]


def _df():
    return pd.DataFrame({
        "shot_id": ["a", "b", "c", "d", "e", "e"],
        "competition": ["A", "A", "A", "B", "B", "B"],
        "is_goal": [True, False, False, True, False, False],
        "is_penalty": [False, True, False, False, False, False],
        "is_shootout": [False, False, False, False, True, False],
        "freeze_frame": ["[]", None, "[]", "[]", "[]", "[]"],
        "sb_xg": [0.1, None, 0.2, 0.3, 0.4, 0.4],
    })


def test_sanity_checks():
    s = sanity_checks(_df())
    # non-penalty, non-shootout rows: a, c, d, e(dup) -> 4 rows, 2 goals
    assert s["np_shots"] == 4
    assert s["np_goal_rate"] == 0.5
    assert s["duplicate_shot_ids"] == 1
    assert s["sb_xg_nulls"] == 1
    assert s["no_ff_non_penalty"] == 0  # the only missing freeze frame is the penalty


def test_sanity_no_ff_non_penalty_counts_open_play_gaps():
    df = _df()
    df.loc[2, "freeze_frame"] = None  # row c: open-play shot, no freeze frame
    df.loc[4, "freeze_frame"] = None  # row e (shoot-out): excluded like penalties
    assert sanity_checks(df)["no_ff_non_penalty"] == 1


def test_to_markdown_fixed_precision():
    t = summarize(_df().drop_duplicates("shot_id"))
    md = to_markdown(t).splitlines()
    assert md[0].startswith("| competition | shots |")
    assert md[1].startswith("|---|") and set(md[1]) == {"|", "-"}
    all_row = md[-1]
    assert all_row.startswith("| ALL | 5 | 2 | 0.400 | 1 | 1 | 1 | 20.0 |")
    t.loc["A", "goal_rate"] = 0.5
    assert "| 0.500 |" in to_markdown(t)


@pytest.mark.parametrize("key_pass_id, pass_, expected", [
    (None, {"cross": True}, "none"),
    ("missing", {"cross": True}, "other"),
    ("kp1", {"through_ball": True}, "through_ball"),
    ("kp1", {"technique": {"name": "Through Ball"}}, "through_ball"),
    ("kp1", {"cut_back": True}, "cutback"),
    ("kp1", {"cross": True}, "cross"),
    ("kp1", {"technique": {"name": "Inswinging"}}, "other"),
    ("kp1", {"cross": True, "cut_back": True}, "cutback"),
    ("kp1", {"cross": True, "through_ball": True}, "through_ball"),
])
def test_assist_type_precedence(key_pass_id, pass_, expected):
    assert assist_type(key_pass_id, {"kp1": pass_}) == expected


def test_assist_type_missing_pass():
    assert assist_type("unknown", {}) == "other"
    assert assist_type(None, {}) == "none"


@pytest.mark.parametrize("base", [{}, {"cross": True}, {"cut_back": True}, {"through_ball": True}])
def test_assist_type_ignores_outcome_flags(base):
    scored = assist_type("kp1", {"kp1": {**base, "goal_assist": True}})
    missed = assist_type("kp1", {"kp1": {**base, "shot_assist": True}})
    assert scored == missed


@pytest.mark.parametrize("flag", FLAGS)
def test_shot_flags(flag):
    ev = shot_event()
    ev["shot"][flag] = True
    row = shots_from_events([ev], MATCH)[0]
    assert {f: row[f] for f in FLAGS} == {f: f == flag for f in FLAGS}


def test_assist_joined_from_events():
    key_pass = {"id": "kp1", "type": {"name": "Pass"}, "pass": {"cross": True}}
    assert shots_from_events([key_pass, shot_event()], MATCH)[0]["assist_type"] == "cross"
