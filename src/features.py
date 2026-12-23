"""Shot geometry features: distance to goal and goal-mouth angle, in metres."""
import numpy as np
import pandas as pd

PITCH_X = 105.0
PITCH_Y = 68.0
GOAL_WIDTH = 7.32

SB_X, SB_Y = 120.0, 80.0  # StatsBomb pitch units


def to_metres(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Convert StatsBomb coordinates to metres (x clipped to the goal line first)."""
    x = np.minimum(np.asarray(x, dtype=float), SB_X)
    y = np.asarray(y, dtype=float)
    return x * PITCH_X / SB_X, y * PITCH_Y / SB_Y


def add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with distance_m and angle_rad (angle subtended by the posts)."""
    x_m, y_m = to_metres(df["x"], df["y"])
    dx = PITCH_X - x_m
    dy = y_m - PITCH_Y / 2
    half = GOAL_WIDTH / 2
    out = df.copy()
    out["distance_m"] = np.hypot(dx, dy)
    out["angle_rad"] = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - half**2)
    return out
