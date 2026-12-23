import math

import numpy as np
import pandas as pd
import pytest

from src.evaluate import load_or_make_split, make_split, reliability, score


def test_split_grouped_and_persistent(tmp_path):
    a = make_split(range(100))
    assert list(a.columns) == ["match_id", "fold"]
    assert len(a) == 100 and a["match_id"].is_unique
    assert (a["fold"] == "test").sum() == 20
    assert set(a["fold"]) == {"train", "test"}
    pd.testing.assert_frame_equal(a, make_split(range(100)))

    path = tmp_path / "s.parquet"
    first = load_or_make_split(range(100), path)
    assert path.exists()
    second = load_or_make_split(range(105), path)
    assert len(second) == 105
    merged = first.merge(second, on="match_id", suffixes=("_a", "_b"))
    assert len(merged) == 100
    assert (merged["fold_a"] == merged["fold_b"]).all()
    assert set(second["fold"]) <= {"train", "test"}


def test_split_path_resolved_at_call_time(tmp_path, monkeypatch):
    import src.evaluate as ev

    path = tmp_path / "patched.parquet"
    monkeypatch.setattr(ev, "SPLIT_PATH", path)
    ev.load_or_make_split(range(10))
    assert path.exists()


def test_score_known_values():
    s = score([0, 1], [0.25, 0.75])
    assert math.isclose(s["brier"], 0.0625)
    assert math.isclose(s["log_loss"], -math.log(0.75))
    assert s["auc"] == 1.0
    assert s["mean_pred"] == 0.5 and s["goal_rate"] == 0.5


def test_metrics_finite_at_extremes():
    s = score([1, 0], [0.0, 1.0])
    # Pins our clip at 1e-6: sklearn's internal clip would give about 36.04 instead.
    assert s["log_loss"] == pytest.approx(-math.log(1e-6))


def test_reliability_bins():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    y = rng.binomial(1, p)
    r = reliability(y, p, n_bins=10)
    assert list(r.columns) == ["bin", "mean_pred", "obs_rate", "n"]
    assert len(r) == 10
    assert r["n"].sum() == 1000
    assert ((r["mean_pred"] - r["obs_rate"]).abs() < 0.1).all()


def test_results_table_format():
    from src.evaluate import results_table

    rows = {
        "a": {"log_loss": 0.123456, "brier": 0.0345678, "auc": 0.71234, "mean_pred": 0.10267, "goal_rate": 0.1},
        "b": {"log_loss": 0.2, "brier": 0.05, "auc": 0.5, "mean_pred": 0.1, "goal_rate": 0.1},
    }
    lines = results_table(rows).splitlines()
    assert len(lines) == 4
    assert lines[0].split("|")[1].strip() == "model"
    assert "| a | 0.1235 | 0.0346 | 0.712 | 0.103 | 0.100 |" == lines[2]
    assert lines[3].startswith("| b |")


def test_gap_table():
    from src.evaluate import gap_table

    scores = {
        "worse": {"log_loss": 0.30, "brier": 0.09},
        "better": {"log_loss": 0.25, "brier": 0.07},
        "StatsBomb xG": {"log_loss": 0.26337, "brier": 0.075},
    }
    assert gap_table(scores).splitlines() == [
        "| model | log_loss_gap | brier_gap |",
        "|---|---|---|",
        "| worse | +0.0366 | +0.0150 |",
        "| better | -0.0134 | -0.0050 |",
    ]


def test_plot_reliability_writes_figure(tmp_path):
    from src.evaluate import plot_reliability

    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.4, size=500)
    y = rng.binomial(1, p)
    path = tmp_path / "figures" / "r.png"
    fig = plot_reliability(y, {"phase2 logreg": p, "StatsBomb xG": p / 2}, "A title", path)
    assert path.read_bytes().startswith(b"\x89PNG")
    ax = fig.axes[0]
    assert ax.get_title() == "A title"
    assert [line.get_label() for line in ax.get_lines()] == [
        "perfect calibration", "phase2 logreg", "StatsBomb xG",
    ]
    assert ax.get_xlim() == ax.get_ylim()
    assert ax.get_xlim()[1] < 1
