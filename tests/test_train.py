import joblib
import numpy as np
import pandas as pd

from src import train
from src.features import add_geometry
from src.train import (
    BASELINE_FEATURES,
    CATEGORICAL,
    CONTEXT_FEATURES,
    FLAGS,
    MODELS,
    fit_baseline,
    fit_context,
    model_frame,
)


def _context_shots(n=2000, seed=0):
    """Synthetic shots from one spot, where only `open_goal` moves the goal rate."""
    rng = np.random.default_rng(seed)
    df = add_geometry(pd.DataFrame({"x": np.full(n, 108.0), "y": np.full(n, 40.0)}))
    df["body_part"] = rng.choice(["Right Foot", "Left Foot", "Head"], n)
    df["technique"] = rng.choice(["Normal", "Volley"], n)
    df["shot_type"] = "Open Play"
    df["play_pattern"] = rng.choice(["Regular Play", "From Corner"], n)
    df["assist_type"] = rng.choice(["none", "cross", "other"], n)
    for flag in FLAGS:
        df[flag] = rng.random(n) < 0.2
    df["is_goal"] = rng.random(n) < np.where(df["open_goal"], 0.7, 0.1)
    return df


def _proba(model, df):
    return model.predict_proba(df[CONTEXT_FEATURES])[:, 1]


def _typed_shots(shot_types, is_penalty):
    n = len(shot_types)
    return pd.DataFrame(
        {
            "shot_id": [str(i) for i in range(n)],
            "match_id": [i % 2 + 1 for i in range(n)],
            "competition": ["X"] * n,
            "x": [108.0] * n,
            "y": [40.0] * n,
            "is_goal": [False] * n,
            "is_penalty": is_penalty,
            "shot_type": shot_types,
            "sb_xg": [0.1] * n,
        }
    )


def test_model_frame_drops_penalties():
    # "2" is a shoot-out penalty under another shot type: the flag decides, not the type.
    shots = _typed_shots(["Open Play", "Penalty", "Open Play", "Open Play"], [False, True, True, False])
    out = model_frame(shots)
    assert list(out["shot_id"]) == ["0", "3"]
    assert not out["is_penalty"].any()
    assert {"fold", "distance_m", "angle_rad"} <= set(out.columns)


def test_model_frame_drops_direct_corners():
    shots = _typed_shots(["Open Play", "Corner", "Free Kick", "Kick Off"], [False] * 4)
    out = model_frame(shots)
    assert list(out["shot_type"]) == ["Open Play", "Free Kick", "Kick Off"]


def test_fit_baseline_monotone():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.uniform(80, 119, n)
    y = rng.uniform(30, 50, n)
    df = pd.DataFrame({"x": x, "y": y})

    df = add_geometry(df)
    p = 1 / (1 + np.exp(-(1.0 - 0.15 * df["distance_m"])))
    df["is_goal"] = rng.random(n) < p
    model = fit_baseline(df)
    probe = add_geometry(pd.DataFrame({"x": [120 - 6 * 120 / 105, 120 - 25 * 120 / 105], "y": [40.0, 40.0]}))
    pr = model.predict_proba(probe[BASELINE_FEATURES])[:, 1]
    assert pr[0] > pr[1]


def test_no_benchmark_leak():
    assert "sb_xg" not in BASELINE_FEATURES
    df = pd.DataFrame(
        {"distance_m": [5.0, 20.0, 10.0, 30.0], "angle_rad": [0.8, 0.2, 0.5, 0.1], "is_goal": [1, 0, 1, 0]}
    )
    assert fit_baseline(df).n_features_in_ == 2


def test_context_features_exclude_leaks():
    leaks = {
        "sb_xg", "outcome", "is_goal", "end_x", "end_y", "end_z", "deflected",
        "saved_to_post", "saved_off_target", "goal_assist", "shot_assist", "key_pass_id",
    }
    assert not leaks & set(CONTEXT_FEATURES)


def test_context_model_learns_flag():
    df = _context_shots()
    model = fit_context(df)
    probe = df.iloc[[0, 0]].copy()
    probe["open_goal"] = [False, True]
    off, on = _proba(model, probe)
    assert on > off


def test_context_model_handles_unseen_category():
    df = _context_shots()
    model = fit_context(df)
    probe = df.iloc[[0]].copy()
    probe["technique"] = "Scorpion"
    p = _proba(model, probe)[0]
    assert np.isfinite(p) and 0 < p < 1


def test_context_model_handles_missing_category():
    df = _context_shots()
    df.loc[::50, CATEGORICAL] = None  # shots.py emits None when StatsBomb omits a name
    model = fit_context(df)
    assert np.isfinite(_proba(model, df)).all()


def test_main_saves_every_model(tmp_path, monkeypatch, capsys):
    shots = _context_shots()
    shots["shot_id"] = [str(i) for i in range(len(shots))]
    shots["match_id"] = np.arange(len(shots)) % 20
    shots["competition"] = "X"
    shots["is_penalty"] = False
    shots["sb_xg"] = 0.1
    path = tmp_path / "shots.parquet"
    shots.to_parquet(path, index=False)
    load = train.load_shots
    monkeypatch.setattr(train, "load_shots", lambda: load(path))
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "models")

    train.main()

    out = capsys.readouterr().out
    assert "train=" in out and "test=" in out
    assert "open_goal" in out and "assist_type_cross" in out
    for name, (features, _) in MODELS.items():
        model = joblib.load(tmp_path / "models" / f"{name}.joblib")
        assert list(model.feature_names_in_) == features
