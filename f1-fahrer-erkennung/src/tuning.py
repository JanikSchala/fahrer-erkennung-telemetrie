"""Hyperparameter-Wahl auf eigenen Tuning-Rennen, damit die Testrennen nie ins Tuning einfließen.

Ablauf: Einige Rennen (je Jahr gleich viele) sind Tuning-Rennen. Jede Einstellung wird in
Leave-one-race-out über genau diese Rennen bewertet (Training: alle anderen Rennen). Die danach
gewählten Einstellungen werden auf allen übrigen Rennen bewertet; diese Rennen waren nie Testrennen
beim Tuning.
"""
import time
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from pathlib import Path

from src.config import RESULT_DIR, SEED
from src.evaluate import evaluate_splits
from src.models import make_models
from src.splits import assert_no_leak

# Namen wie in make_models: make_pipeline benennt die Schritte nach der Klasse in Kleinbuchstaben.
GRIDS: dict[str, dict | list[dict]] = {
    "logreg_l2": {"pca__n_components": [0.8, 0.9, 0.95], "logisticregression__C": [0.003, 0.03, 0.3]},
    "logreg_l1": {"logisticregression__C": [0.01, 0.03, 0.1]},
    "lda": [{"pca__n_components": [0.5, 0.8, 0.9, 0.95], "lineardiscriminantanalysis__solver": ["svd"]},
            {"pca__n_components": [0.5, 0.8, 0.9, 0.95], "lineardiscriminantanalysis__solver": ["lsqr"],
             "lineardiscriminantanalysis__shrinkage": ["auto"]}],
    "knn": {"pca__n_components": [0.8, 0.95], "kneighborsclassifier__n_neighbors": [5, 15, 35, 75]},
    "tree": {"max_depth": [6, 12, 24], "min_samples_leaf": [5, 20]},
    "forest": {"max_features": ["sqrt", 0.05], "min_samples_leaf": [1, 3]},
}

# Nachtrag: Werte jenseits des Rands, wo das erste Gitter am Rand gewonnen hat.
EXTENSIONS: dict[str, dict | list[dict]] = {
    "logreg_l2": {"pca__n_components": [0.95, 0.99], "logisticregression__C": [0.0003, 0.001]},
    "lda": {"pca__n_components": [0.97, 0.99], "lineardiscriminantanalysis__solver": ["svd"]},
    "knn": {"pca__n_components": [0.8], "kneighborsclassifier__n_neighbors": [1, 3]},
    "tree": {"max_depth": [12], "min_samples_leaf": [50, 100]},
    "forest": {"max_features": [0.1], "min_samples_leaf": [3, 5]},
}


def pick_tuning_races(df: pd.DataFrame, per_year: int = 3, seed: int = SEED) -> list[str]:
    """Je Jahr höchstens per_year zufällig gewählte Rennen (fester Seed, ohne Fahrer oder Labels)."""
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for year, races in df.groupby("year")["race_id"].unique().items():
        races = sorted(races)
        picked += sorted(rng.choice(races, size=min(per_year, len(races)), replace=False).tolist())
    return picked


def _fold(df: pd.DataFrame, race: str) -> tuple[np.ndarray, np.ndarray]:
    races = df["race_id"].to_numpy()
    test, train = np.flatnonzero(races == race), np.flatnonzero(races != race)
    assert_no_leak(df, train, test)
    return train, test


def tuning_splits(df: pd.DataFrame, tuning_races: list[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Test = je ein Tuning-Rennen, Training = alle anderen Rennen."""
    for race in sorted(tuning_races):
        yield _fold(df, race)


def evaluation_splits(df: pd.DataFrame, tuning_races: list[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Test = je ein Rennen, das kein Tuning-Rennen ist, Training = alle anderen Rennen."""
    for race in sorted(set(df["race_id"]) - set(tuning_races)):
        yield _fold(df, race)


def tune(name: str, X: np.ndarray, y: np.ndarray, df: pd.DataFrame, tuning_races: list[str],
         grid: dict | list[dict] | None = None, n_jobs: int = 1) -> pd.DataFrame:
    """Alle Einstellungen des Gitters über die Tuning-Rennen bewerten, beste zuerst.

    n_jobs verteilt die Folds auf Kerne; auf dem Server immer klein halten.
    """
    rows = []
    for params in ParameterGrid(GRIDS[name] if grid is None else grid):
        t0 = time.perf_counter()
        model = make_models()[name].set_params(**params)
        res = evaluate_splits(model, X, y, list(tuning_splits(df, tuning_races)), n_jobs=n_jobs)
        rows.append({**params, "accuracy": res.accuracy, "top3": res.top3,
                     "seconds": time.perf_counter() - t0})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False, kind="stable").reset_index(drop=True)


def _coerce(value):
    """CSV-Werte zurück in Python-Typen: '0.05' -> 0.05, 12.0 -> 12, 'sqrt' bleibt."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value.item() if isinstance(value, np.generic) else value


def best_settings(name: str, result_dir: Path = RESULT_DIR) -> dict:
    """Beste Einstellung aus tuning_<name>.csv und dem Nachtrag tuning_<name>_ext.csv.

    KNN mit k=1 zählt nicht: ein einzelner Nachbar gibt nur Wahrscheinlichkeiten 0 oder 1, also keine
    Rangfolge (Top-3 fällt auf 43 %), und reagiert auf jede verrauschte Runde.
    """
    files = [Path(result_dir) / f"tuning_{name}{s}.csv" for s in ("", "_ext")]
    table = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    if "kneighborsclassifier__n_neighbors" in table:
        table = table[table["kneighborsclassifier__n_neighbors"] != 1]
    best = table.sort_values("accuracy", ascending=False, kind="stable").iloc[0]
    return {k: _coerce(v) for k, v in best.drop(["accuracy", "top3", "seconds"]).items() if not pd.isna(v)}
