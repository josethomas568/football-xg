"""Extract one row per shot from cached raw StatsBomb events."""
import json
import logging
from pathlib import Path

import pandas as pd

from src.load import RAW_DIR

log = logging.getLogger(__name__)

SHOTS_PATH: Path = Path("data/processed/shots.parquet")

COLUMNS = [
    "shot_id", "match_id", "competition", "season", "team", "player", "period",
    "minute", "second", "x", "y", "end_x", "end_y", "end_z", "outcome",
    "is_goal", "body_part", "technique", "shot_type", "play_pattern",
    "first_time", "under_pressure", "key_pass_id", "freeze_frame", "sb_xg",
    "is_penalty", "is_shootout", "one_on_one", "open_goal", "aerial_won",
    "redirect", "follows_dribble", "assist_type",
]


def _name(d: dict, key: str):
    v = d.get(key)
    return v.get("name") if v else None


def assist_type(key_pass_id: str | None, passes: dict[str, dict]) -> str:
    """Classify the key pass. `passes` maps event id to its `pass` object.

    Never reads `goal_assist`/`shot_assist`: they reveal the shot's outcome.
    """
    if not key_pass_id:
        return "none"
    p = passes.get(key_pass_id)
    if p is None:
        return "other"
    if p.get("through_ball") or _name(p, "technique") == "Through Ball":
        return "through_ball"
    if p.get("cut_back"):
        return "cutback"
    if p.get("cross"):
        return "cross"
    return "other"


def shots_from_events(events: list[dict], match: dict) -> list[dict]:
    passes = {
        ev["id"]: ev.get("pass", {})
        for ev in events
        if ev.get("type", {}).get("name") == "Pass"
    }
    rows = []
    for ev in events:
        if ev.get("type", {}).get("name") != "Shot":
            continue
        shot = ev.get("shot", {})
        end = shot.get("end_location") or [None, None]
        outcome = _name(shot, "outcome")
        shot_type = _name(shot, "type")
        freeze = shot.get("freeze_frame")
        loc = ev["location"]
        rows.append({
            "shot_id": ev["id"],
            "match_id": match["match_id"],
            "competition": match["competition"]["competition_name"],
            "season": match["season"]["season_name"],
            "team": _name(ev, "team"),
            "player": _name(ev, "player"),
            "period": ev["period"],
            "minute": ev["minute"],
            "second": ev["second"],
            "x": loc[0],
            "y": loc[1],
            "end_x": end[0],
            "end_y": end[1],
            "end_z": end[2] if len(end) > 2 else None,
            "outcome": outcome,
            "is_goal": outcome == "Goal",
            "body_part": _name(shot, "body_part"),
            "technique": _name(shot, "technique"),
            "shot_type": shot_type,
            "play_pattern": _name(ev, "play_pattern"),
            "first_time": bool(shot.get("first_time", False)),
            "under_pressure": bool(ev.get("under_pressure", False)),
            "key_pass_id": shot.get("key_pass_id") or None,
            "freeze_frame": json.dumps(freeze) if freeze is not None else None,
            "sb_xg": shot.get("statsbomb_xg"),
            "is_penalty": shot_type == "Penalty",
            "is_shootout": ev["period"] == 5,
            "one_on_one": bool(shot.get("one_on_one", False)),
            "open_goal": bool(shot.get("open_goal", False)),
            "aerial_won": bool(shot.get("aerial_won", False)),
            "redirect": bool(shot.get("redirect", False)),
            "follows_dribble": bool(shot.get("follows_dribble", False)),
            "assist_type": assist_type(shot.get("key_pass_id"), passes),
        })
    return rows


def build_shots_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    rows: list[dict] = []
    seen_matches: set = set()
    for mf in sorted(raw_dir.glob("matches/*/*.json")):
        for match in json.loads(mf.read_text()):
            mid = match["match_id"]
            if mid in seen_matches:
                continue
            seen_matches.add(mid)
            ev_path = raw_dir / "events" / f"{mid}.json"
            if not ev_path.exists():
                log.warning("missing events file for match %s", mid)
                continue
            rows.extend(shots_from_events(json.loads(ev_path.read_text()), match))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates("shot_id")
    return df.sort_values(["match_id", "period", "minute", "second"]).reset_index(drop=True)


def _summ(g: pd.DataFrame) -> dict:
    n = len(g)
    goals = int(g["is_goal"].sum())
    nff = int(g["freeze_frame"].isna().sum())
    return {
        "shots": n,
        "goals": goals,
        "goal_rate": float(round(goals / n, 3)) if n else 0.0,
        "penalties": int(g["is_penalty"].sum()),
        "shootout": int(g["is_shootout"].sum()),
        "no_freeze_frame": nff,
        "no_ff_pct": float(round(100 * nff / n, 1)) if n else 0.0,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-competition summary (shots desc) plus a final ALL row."""
    rows = {name: _summ(g) for name, g in df.groupby("competition")}
    out = pd.DataFrame.from_dict(rows, orient="index").sort_values("shots", ascending=False, kind="stable")
    out.loc["ALL"] = _summ(df)
    for c in ["shots", "goals", "penalties", "shootout", "no_freeze_frame"]:
        out[c] = out[c].astype(int)
    out.index.name = "competition"
    return out


def sanity_checks(df: pd.DataFrame) -> dict:
    """Headline numbers used to sanity-check the table."""
    np_ = df[~df["is_penalty"] & ~df["is_shootout"]]
    return {
        "np_shots": len(np_),
        "np_goal_rate": float(round(np_["is_goal"].mean(), 4)) if len(np_) else 0.0,
        "duplicate_shot_ids": int(df["shot_id"].duplicated().sum()),
        "sb_xg_nulls": int(df["sb_xg"].isna().sum()),
        "no_ff_non_penalty": int(np_["freeze_frame"].isna().sum()),
    }


def to_markdown(summary: pd.DataFrame) -> str:
    """Render the summary as a markdown table (goal_rate 3 dp, no_ff_pct 1 dp)."""
    fmt = {"goal_rate": "{:.3f}", "no_ff_pct": "{:.1f}"}
    cols = [summary.index.name or "competition", *summary.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, name in enumerate(summary.index):  # not iterrows: it upcasts ints to float
        cells = [str(name)] + [fmt.get(c, "{}").format(summary[c].iloc[i]) for c in summary.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    df = build_shots_table()
    SHOTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SHOTS_PATH, index=False)
    print(f"wrote {len(df)} shots to {SHOTS_PATH}")
    print()
    print(to_markdown(summarize(df)))
    print()
    for k, v in sanity_checks(df).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
