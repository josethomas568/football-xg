"""Persistent grouped train/test split, scoring metrics and reliability bins."""
import zlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
SPLIT_PATH = Path("data/processed/split.parquet")
EPS = 1e-6


def make_split(match_ids: Iterable[int], test_size: float = 0.2, seed: int = SEED) -> pd.DataFrame:
    """Match-grouped split: one row per unique match_id, fold in {train, test}."""
    ids = np.array(sorted(set(match_ids)))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    _, test_idx = next(splitter.split(ids, groups=ids))
    fold = np.full(len(ids), "train", dtype=object)
    fold[test_idx] = "test"
    return pd.DataFrame({"match_id": ids, "fold": fold})


def _hash_fold(match_id: int) -> str:
    return "test" if zlib.crc32(str(match_id).encode()) % 5 == 0 else "train"


def load_or_make_split(match_ids: Iterable[int], path: Path | None = None) -> pd.DataFrame:
    """Read the saved split (adding unseen matches by hash) or create and save it."""
    path = SPLIT_PATH if path is None else Path(path)
    ids = sorted(set(match_ids))
    if path.exists():
        split = pd.read_parquet(path)
        known = set(split["match_id"])
        new = [m for m in ids if m not in known]
        if not new:
            return split
        extra = pd.DataFrame({"match_id": new, "fold": [_hash_fold(m) for m in new]})
        split = pd.concat([split, extra], ignore_index=True).sort_values("match_id", ignore_index=True)
    else:
        split = make_split(ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_parquet(path, index=False)
    return split


def score(y, p) -> dict[str, float]:
    """Log loss, Brier, AUC (report only), mean prediction and goal rate."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    return {
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
        "mean_pred": float(p.mean()),
        "goal_rate": float(y.mean()),
    }


def reliability(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Quantile-binned mean predicted vs observed goal rate."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    g = df.groupby("bin")
    return pd.DataFrame(
        {"mean_pred": g["p"].mean(), "obs_rate": g["y"].mean(), "n": g.size()}
    ).reset_index()
