import math

import numpy as np
import pandas as pd
import pytest

from src.features import add_geometry, to_metres


def _geo(x, y):
    out = add_geometry(pd.DataFrame({"x": x, "y": y}))
    return out["distance_m"].to_numpy(), out["angle_rad"].to_numpy()


def test_penalty_spot():
    d, a = _geo([108.0], [40.0])
    assert d[0] == pytest.approx(10.5, abs=1e-6)
    assert a[0] == pytest.approx(2 * math.atan(3.66 / 10.5), abs=1e-6)
    assert a[0] == pytest.approx(0.6708, abs=1e-4)


def test_goal_line_and_behind():
    d, a = _geo([120.0, 120.0, 120.5], [40.0, 30.0, 40.0])
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert a[0] == pytest.approx(math.pi, abs=1e-6)
    assert a[1] == pytest.approx(0.0, abs=1e-6)
    assert d[2] == pytest.approx(d[0], abs=1e-6)
    assert a[2] == pytest.approx(a[0], abs=1e-6)
    assert not np.isnan(d).any() and not np.isnan(a).any()


def test_symmetry():
    d, a = _geo([100.0, 100.0], [30.0, 50.0])
    assert d[0] == pytest.approx(d[1], abs=1e-6)
    assert a[0] == pytest.approx(a[1], abs=1e-6)


def test_angle_decreases_with_distance():
    d, a = _geo([115.0, 105.0, 90.0, 70.0], [40.0] * 4)
    assert (np.diff(a) < 0).all()
    assert (np.diff(d) > 0).all()


def test_to_metres_corners():
    x, y = to_metres(np.array([0.0, 120.0]), np.array([0.0, 80.0]))
    assert x == pytest.approx([0.0, 105.0])
    assert y == pytest.approx([0.0, 68.0])


def test_add_geometry_returns_copy():
    df = pd.DataFrame({"x": [108.0], "y": [40.0]})
    out = add_geometry(df)
    assert "distance_m" not in df.columns
    assert "distance_m" in out.columns
