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

from src.konstanten import ERGEBNISORDNER, ZUFALLSSTARTWERT
from src.bewertung import ueber_aufteilungen_bewerten
from src.modelle import modelle_erzeugen
from src.aufteilung import pruefe_keine_ueberschneidung
from src.stufe_a import stufe_a_rechnen, stufe_a_zusammenfassen

# Namen wie in modelle_erzeugen: make_pipeline benennt die Schritte nach der Klasse in Kleinbuchstaben.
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

# Stufe A: binäre Duelle mit wenigen Runden (Rennhälfte etwa 22, LORO etwa 700). Deshalb schwächere
# Regularisierung und kleinere Bäume als in Stufe B; max_iter höher, damit saga konvergiert.
STAGE_A_GRIDS: dict[str, dict | list[dict]] = {
    "logreg_l2": {"pca__n_components": [0.8, 0.9, 0.95, 0.99], "logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
    "logreg_l1": {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3, 10], "logisticregression__max_iter": [2000]},
    "lda": [{"pca__n_components": [0.5, 0.8, 0.9, 0.95, 0.99], "lineardiscriminantanalysis__solver": ["svd"]},
            {"pca__n_components": [0.5, 0.8, 0.9, 0.95, 0.99], "lineardiscriminantanalysis__solver": ["lsqr"],
             "lineardiscriminantanalysis__shrinkage": ["auto"]}],
    "knn": {"pca__n_components": [0.8, 0.95], "kneighborsclassifier__n_neighbors": [3, 5, 9, 15]},
    "tree": {"max_depth": [2, 4, 8, 16], "min_samples_leaf": [1, 3, 5, 10, 20]},
    "forest": {"max_features": ["sqrt", 0.05, 0.2], "min_samples_leaf": [1, 3, 5]},
}

# In der Rennhälfte hat ein Duell mindestens 8 Trainingsrunden (min_laps 8 je Fahrer, halbiert).
STAGE_A_OVERRIDES: dict[str, dict] = {
    "same_race_halves": {"knn": {"pca__n_components": [0.8, 0.95], "kneighborsclassifier__n_neighbors": [3, 5, 7]}},
}

# Nachtrag Stufe A: Werte jenseits des Rands (je Modus).
STAGE_A_EXTENSIONS: dict[str, dict] = {
    "same_race_halves": {
        "logreg_l2": {"pca__n_components": [0.95, 0.99], "logisticregression__C": [30, 100]},
        "logreg_l1": {"logisticregression__C": [30, 100], "logisticregression__max_iter": [2000]},
    },
    "loro": {
        "logreg_l2": {"pca__n_components": [0.5, 0.8], "logisticregression__C": [0.0001, 0.0003]},
        "logreg_l1": {"logisticregression__C": [0.003, 0.01], "logisticregression__max_iter": [2000]},
        "lda": [{"pca__n_components": [0.2, 0.3], "lineardiscriminantanalysis__solver": ["svd"]},
                {"pca__n_components": [0.2, 0.3], "lineardiscriminantanalysis__solver": ["lsqr"],
                 "lineardiscriminantanalysis__shrinkage": ["auto"]}],
        "knn": {"pca__n_components": [0.5], "kneighborsclassifier__n_neighbors": [5, 15]},
        "tree": {"max_depth": [1], "min_samples_leaf": [1]},
        "forest": {"max_features": [0.5], "min_samples_leaf": [1, 3]},
    },
}


def stage_a_grid(name: str, mode: str) -> dict | list[dict]:
    """Gitter für Stufe A, mit den Ausnahmen je Modus."""
    return STAGE_A_OVERRIDES.get(mode, {}).get(name, STAGE_A_GRIDS[name])

# Kontrollmodell (16 Kontrollmerkmale statt 1605 Telemetrie-Merkmale): eigene Einstellungen, damit es fair ist.
NUISANCE_GRIDS: dict[str, dict] = {
    "forest": {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 5, 20, 50]},
    "logreg_l2": {"pca__n_components": [0.99], "logisticregression__C": [0.01, 0.1, 1, 10]},
}


def pick_tuning_races(df: pd.DataFrame, per_year: int = 3, seed: int = ZUFALLSSTARTWERT) -> list[str]:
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
    pruefe_keine_ueberschneidung(df, train, test)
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
        model = modelle_erzeugen()[name].set_params(**params)
        res = ueber_aufteilungen_bewerten(model, X, y, list(tuning_splits(df, tuning_races)), prozesse=n_jobs)
        rows.append({**params, "accuracy": res.genauigkeit, "top3": res.top3,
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


def best_settings(name: str, result_dir: Path = ERGEBNISORDNER, prefix: str = "tuning_",
                  score: str = "accuracy") -> dict:
    """Beste Einstellung aus tuning_<name>.csv und dem Nachtrag tuning_<name>_ext.csv.

    KNN mit k=1 zählt nicht: ein einzelner Nachbar gibt nur Wahrscheinlichkeiten 0 oder 1, also keine
    Rangfolge (Top-3 fällt auf 43 %), und reagiert auf jede verrauschte Runde.
    """
    files = [Path(result_dir) / f"{prefix}{name}{s}.csv" for s in ("", "_ext")]
    table = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    if "kneighborsclassifier__n_neighbors" in table:
        table = table[table["kneighborsclassifier__n_neighbors"] != 1]
    best = table.sort_values(score, ascending=False, kind="stable").iloc[0]
    meta = {"accuracy", "top3", "seconds", "n_duels", "n_skipped", "mean_acc", "median_acc",
            "share_above_0_6", "mean_auc", "chance", "mode"}
    return {k: _coerce(v) for k, v in best.items() if k not in meta and not pd.isna(v)}


def tuned_models(prefix: str, result_dir: Path = ERGEBNISORDNER, score: str = "accuracy", n_jobs: int = 1) -> dict:
    """modelle_erzeugen() mit den besten Einstellungen aus {prefix}<modell>.csv; ohne Datei bleibt der Standard."""
    models = modelle_erzeugen(prozesse=n_jobs)
    for name, model in models.items():
        if (Path(result_dir) / f"{prefix}{name}.csv").exists():
            model.set_params(**best_settings(name, result_dir, prefix, score))
    return models


def tune_stage_a(name: str, df: pd.DataFrame, tuning_races: list[str], mode: str,
                 grid: dict | list[dict] | None = None, n_jobs: int = 1) -> pd.DataFrame:
    """Jede Einstellung auf den Duellen der Tuning-Rennen bewerten (mittlere Genauigkeit), beste zuerst."""
    rows = []
    for params in ParameterGrid(stage_a_grid(name, mode) if grid is None else grid):
        t0 = time.perf_counter()
        model = modelle_erzeugen()[name].set_params(**params)
        table = stufe_a_rechnen(df, {name: model}, mode, nur_testen=tuning_races, prozesse=n_jobs)
        s = stufe_a_zusammenfassen(table, mode)
        rec = s.loc[name] if name in s.index else pd.Series({"n_duels": 0, "mean_acc": np.nan, "mean_auc": np.nan})
        rows.append({**params, "mean_acc": rec["mean_acc"], "mean_auc": rec["mean_auc"],
                     "n_duels": int(rec["n_duels"]), "seconds": time.perf_counter() - t0})
    return pd.DataFrame(rows).sort_values("mean_acc", ascending=False, kind="stable").reset_index(drop=True)
