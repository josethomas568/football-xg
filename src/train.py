"""Fit the distance+angle logistic regression baseline (non-penalty shots)."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import load_or_make_split
from src.features import add_geometry
from src.shots import SHOTS_PATH

BASELINE_FEATURES = ["distance_m", "angle_rad"]
MODEL_DIR = Path("models")
LOAD_COLUMNS = ["shot_id", "match_id", "competition", "x", "y", "is_goal", "is_penalty", "sb_xg"]


def load_shots(path: Path = SHOTS_PATH) -> pd.DataFrame:
    """Read only the needed columns (never freeze_frame)."""
    return pd.read_parquet(path, columns=LOAD_COLUMNS)


def model_frame(shots: pd.DataFrame) -> pd.DataFrame:
    """Non-penalty shots with geometry and the persistent match-grouped fold."""
    df = add_geometry(shots[~shots["is_penalty"].astype(bool)])
    split = load_or_make_split(shots["match_id"])
    return df.merge(split, on="match_id", how="left", validate="many_to_one")


def fit_baseline(train: pd.DataFrame) -> Pipeline:
    """Standardised logistic regression; no resampling, no class weights."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    return model.fit(train[BASELINE_FEATURES], train["is_goal"].astype(int))


def main() -> None:
    frame = model_frame(load_shots())
    train = frame[frame["fold"] == "train"]
    test = frame[frame["fold"] == "test"]
    model = fit_baseline(train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "phase2_logreg.joblib")
    coef = dict(zip(BASELINE_FEATURES, model[-1].coef_[0]))
    print(f"train={len(train)} test={len(test)} coef={coef} intercept={model[-1].intercept_[0]:.4f}")


if __name__ == "__main__":
    main()
