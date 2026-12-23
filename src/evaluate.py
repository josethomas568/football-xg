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


FIG_DIR = Path("reports/figures")
_MARKERS = {"phase2 logreg": "o", "phase3 logreg": "D", "StatsBomb xG": "s"}
_COLS = [("log_loss", 4), ("brier", 4), ("auc", 3), ("mean_pred", 3), ("goal_rate", 3)]


def results_table(rows: dict[str, dict]) -> str:
    """Markdown metrics table, rows in the given order."""
    head = "| model | " + " | ".join(c for c, _ in _COLS) + " |"
    sep = "|" + "---|" * (len(_COLS) + 1)
    body = [
        f"| {name} | " + " | ".join(f"{m[c]:.{d}f}" for c, d in _COLS) + " |"
        for name, m in rows.items()
    ]
    return "\n".join([head, sep, *body])


def gap_table(scores: dict[str, dict], benchmark: str = "StatsBomb xG") -> str:
    """Markdown log loss and Brier gaps (model minus benchmark), benchmark row left out."""
    ref = scores[benchmark]
    body = [
        f"| {name} | {m['log_loss'] - ref['log_loss']:+.4f} | {m['brier'] - ref['brier']:+.4f} |"
        for name, m in scores.items()
        if name != benchmark
    ]
    return "\n".join(["| model | log_loss_gap | brier_gap |", "|---|---|---|", *body])


def plot_reliability(y, preds: dict[str, np.ndarray], title: str, path: Path):
    """Save a reliability figure with one decile curve per entry of preds; return it."""
    from matplotlib.figure import Figure  # no pyplot, so no display backend is needed

    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    for name, p in preds.items():
        r = reliability(y, p)
        ax.plot(r["mean_pred"], r["obs_rate"], marker=_MARKERS[name], label=name)
    plotted = [v for line in ax.get_lines()[1:] for v in (*line.get_xdata(), *line.get_ydata())]
    lim = min(1.0, float(max(plotted)) + 0.03)  # [1:] skips the 0-1 diagonal
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted xG")
    ax.set_ylabel("Observed goal rate")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "Data: StatsBomb open data", fontsize=8, color="grey")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig


def main() -> None:
    import joblib

    from src import train  # imported here: train imports evaluate

    frame = train.model_frame(train.load_shots())
    tr = frame[frame["fold"] == "train"]
    te = frame[frame["fold"] == "test"]

    y = te["is_goal"].astype(int).to_numpy()
    preds = {
        "constant (train goal rate)": np.full(len(te), tr["is_goal"].astype(int).mean()),
    }
    for name, (features, _) in train.MODELS.items():
        model = joblib.load(train.MODEL_DIR / f"{name}.joblib")
        preds[name.replace("_", " ")] = model.predict_proba(te[features])[:, 1]
    preds["StatsBomb xG"] = te["sb_xg"].to_numpy(dtype=float)
    rows = {name: score(y, p) for name, p in preds.items()}
    print(results_table(rows))
    print()
    print(gap_table(rows))
    print()
    print(f"test shots={len(te)} test matches={te['match_id'].nunique()} "
          f"train shots={len(tr)} train matches={tr['match_id'].nunique()}")

    figures = {
        "Phase 2": ["phase2 logreg", "StatsBomb xG"],
        "Phase 3": ["phase2 logreg", "phase3 logreg", "StatsBomb xG"],
    }
    for phase, names in figures.items():
        plot_reliability(
            y,
            {name: preds[name] for name in names},
            f"{phase} reliability (test fold, no penalties or direct corners)",
            FIG_DIR / f"{phase.lower().replace(' ', '')}_reliability.png",
        )


if __name__ == "__main__":
    main()
