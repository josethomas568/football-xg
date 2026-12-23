"""Fit the baseline and context logistic regressions (no penalties or direct corners)."""
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import load_or_make_split
from src.features import add_geometry
from src.shots import SHOTS_PATH

BASELINE_FEATURES = ["distance_m", "angle_rad"]
# Context features: only what is known when the ball is struck.
CATEGORICAL = ["body_part", "technique", "shot_type", "play_pattern", "assist_type"]
FLAGS = [
    "first_time", "under_pressure", "one_on_one", "open_goal", "aerial_won",
    "redirect", "follows_dribble",
]
CONTEXT_FEATURES = BASELINE_FEATURES + CATEGORICAL + FLAGS
MODEL_DIR = Path("models")
LOAD_COLUMNS = [
    "shot_id", "match_id", "competition", "x", "y", "is_goal", "is_penalty", "sb_xg",
    *CATEGORICAL, *FLAGS,
]


def load_shots(path: Path = SHOTS_PATH) -> pd.DataFrame:
    """Read only the needed columns (never freeze_frame)."""
    return pd.read_parquet(path, columns=LOAD_COLUMNS)


def model_frame(shots: pd.DataFrame) -> pd.DataFrame:
    """Shots except penalties and direct corners, with geometry and the persistent match-grouped fold."""
    keep = ~shots["is_penalty"].astype(bool) & (shots["shot_type"] != "Corner")
    df = add_geometry(shots[keep])
    split = load_or_make_split(shots["match_id"])
    return df.merge(split, on="match_id", how="left", validate="many_to_one")


def fit_baseline(train: pd.DataFrame) -> Pipeline:
    """Standardised logistic regression; no resampling, no class weights."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    return model.fit(train[BASELINE_FEATURES], train["is_goal"].astype(int))


def fit_context(train: pd.DataFrame) -> Pipeline:
    """Logistic regression on geometry, one-hot shot context and pre-shot flags."""
    encode = ColumnTransformer(
        [
            ("scale", StandardScaler(), BASELINE_FEATURES),
            # Rare and unseen categories share one "infrequent" column, where there is one.
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), CATEGORICAL),
            ("flags", "passthrough", FLAGS),
        ],
        verbose_feature_names_out=False,
    )
    model = make_pipeline(encode, LogisticRegression(C=1.0, max_iter=1000))
    return model.fit(train[CONTEXT_FEATURES], train["is_goal"].astype(int))


# name -> (input columns, fit function)
MODELS: dict[str, tuple[list[str], Callable]] = {
    "phase2_logreg": (BASELINE_FEATURES, fit_baseline),
    "phase3_logreg": (CONTEXT_FEATURES, fit_context),
}


def main() -> None:
    frame = model_frame(load_shots())
    train = frame[frame["fold"] == "train"]
    test = frame[frame["fold"] == "test"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"train={len(train)} test={len(test)}")
    for name, (_, fit) in MODELS.items():
        model = fit(train)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        coef = dict(zip(model[:-1].get_feature_names_out(), model[-1].coef_[0].round(4).tolist()))
        print(f"{name}: coef={coef} intercept={model[-1].intercept_[0]:.4f}")


if __name__ == "__main__":
    main()
