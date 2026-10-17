import numpy as np
import pandas as pd

from src.train import BASELINE_FEATURES, fit_baseline, model_frame


def test_model_frame_drops_penalties(tmp_path, monkeypatch):
    import src.evaluate as ev

    monkeypatch.setattr(ev, "SPLIT_PATH", tmp_path / "split.parquet")
    shots = pd.DataFrame(
        {
            "shot_id": ["a", "b", "c", "d"],
            "match_id": [1, 1, 2, 2],
            "competition": ["X"] * 4,
            "x": [100.0, 108.0, 110.0, 105.0],
            "y": [40.0, 40.0, 35.0, 45.0],
            "is_goal": [False, True, False, True],
            "is_penalty": [False, True, True, False],  # c is a shoot-out penalty
            "sb_xg": [0.1, 0.76, 0.76, 0.2],
        }
    )
    out = model_frame(shots)
    assert len(out) == 2
    assert not out["is_penalty"].any()
    assert {"fold", "distance_m", "angle_rad"} <= set(out.columns)


def test_fit_baseline_monotone():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.uniform(80, 119, n)
    y = rng.uniform(30, 50, n)
    df = pd.DataFrame({"x": x, "y": y})
    from src.features import add_geometry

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
