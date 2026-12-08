"""Einstellungen (Hyperparameter) auf eigenen Tuning-Rennen wählen, damit die Testrennen nie ins Tuning einfließen.

Ablauf: Einige Rennen (je Jahr gleich viele) sind Tuning-Rennen. Jede Einstellung wird mit
Leave-one-race-out über genau diese Rennen bewertet (Training: alle anderen Rennen). Die danach
gewählten Einstellungen werden auf allen übrigen Rennen bewertet; diese Rennen waren beim Tuning
nie Testrennen.
"""
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.aufteilung import pruefe_keine_ueberschneidung
from src.bewertung import ueber_aufteilungen_bewerten
from src.konstanten import ERGEBNISORDNER, ZUFALLSSTARTWERT, probelauf
from src.modelle import modelle_erzeugen
from src.stufe_a import stufe_a_rechnen, stufe_a_zusammenfassen

# Je Modell die Einstellungen, die durchprobiert werden. Die Schlüssel sind Namen aus scikit-learn:
# make_pipeline benennt die Schritte nach der Klasse in Kleinbuchstaben (pca__n_components …).
GITTER: dict[str, dict | list[dict]] = {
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
GITTER_NACHTRAG: dict[str, dict | list[dict]] = {
    "logreg_l2": {"pca__n_components": [0.95, 0.99], "logisticregression__C": [0.0003, 0.001]},
    "lda": {"pca__n_components": [0.97, 0.99], "lineardiscriminantanalysis__solver": ["svd"]},
    "knn": {"pca__n_components": [0.8], "kneighborsclassifier__n_neighbors": [1, 3]},
    "tree": {"max_depth": [12], "min_samples_leaf": [50, 100]},
    "forest": {"max_features": [0.1], "min_samples_leaf": [3, 5]},
}

# Stufe A: binäre Duelle mit wenigen Runden (Rennhälfte etwa 22, LORO etwa 700). Deshalb schwächere
# Regularisierung und kleinere Bäume als in Stufe B; max_iter höher, damit saga konvergiert.
GITTER_STUFE_A: dict[str, dict | list[dict]] = {
    "logreg_l2": {"pca__n_components": [0.8, 0.9, 0.95, 0.99], "logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
    "logreg_l1": {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3, 10], "logisticregression__max_iter": [2000]},
    "lda": [{"pca__n_components": [0.5, 0.8, 0.9, 0.95, 0.99], "lineardiscriminantanalysis__solver": ["svd"]},
            {"pca__n_components": [0.5, 0.8, 0.9, 0.95, 0.99], "lineardiscriminantanalysis__solver": ["lsqr"],
             "lineardiscriminantanalysis__shrinkage": ["auto"]}],
    "knn": {"pca__n_components": [0.8, 0.95], "kneighborsclassifier__n_neighbors": [3, 5, 9, 15]},
    "tree": {"max_depth": [2, 4, 8, 16], "min_samples_leaf": [1, 3, 5, 10, 20]},
    "forest": {"max_features": ["sqrt", 0.05, 0.2], "min_samples_leaf": [1, 3, 5]},
}

# In der Rennhälfte hat ein Duell mindestens 8 Trainingsrunden (mindestens 8 Runden je Fahrer, halbiert).
GITTER_STUFE_A_AUSNAHMEN: dict[str, dict] = {
    "same_race_halves": {"knn": {"pca__n_components": [0.8, 0.95], "kneighborsclassifier__n_neighbors": [3, 5, 7]}},
}

# Nachtrag Stufe A: Werte jenseits des Rands (je Modus).
GITTER_STUFE_A_NACHTRAG: dict[str, dict] = {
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


def gitter_stufe_a(name: str, modus: str) -> dict | list[dict]:
    """Gitter für Stufe A, mit den Ausnahmen je Modus."""
    return GITTER_STUFE_A_AUSNAHMEN.get(modus, {}).get(name, GITTER_STUFE_A[name])

# Kontrollmodell (16 Kontrollmerkmale statt 1605 Telemetrie-Merkmale): eigene Einstellungen, damit es fair ist.
GITTER_KONTROLLMODELL: dict[str, dict] = {
    "forest": {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 5, 20, 50]},
    "logreg_l2": {"pca__n_components": [0.99], "logisticregression__C": [0.01, 0.1, 1, 10]},
}


def tuning_rennen_waehlen(runden: pd.DataFrame, je_jahr: int = 3,
                          zufallsstartwert: int = ZUFALLSSTARTWERT) -> list[str]:
    """Je Jahr höchstens je_jahr zufällig gewählte Rennen (fester Startwert, ohne Blick auf Fahrer)."""
    zufall = np.random.default_rng(zufallsstartwert)
    gewaehlt: list[str] = []
    for _, rennen_des_jahres in runden.groupby("year")["race_id"].unique().items():
        rennen_des_jahres = sorted(rennen_des_jahres)
        gewaehlt += sorted(zufall.choice(rennen_des_jahres, size=min(je_jahr, len(rennen_des_jahres)),
                                         replace=False).tolist())
    return gewaehlt


def _ein_rennen_als_test(runden: pd.DataFrame, testrennen: str) -> tuple[np.ndarray, np.ndarray]:
    """Training auf allen anderen Rennen, Test auf testrennen (Zeilenpositionen)."""
    rennen = runden["race_id"].to_numpy()
    test, training = np.flatnonzero(rennen == testrennen), np.flatnonzero(rennen != testrennen)
    pruefe_keine_ueberschneidung(runden, training, test)
    return training, test


def aufteilungen_tuning(runden: pd.DataFrame, tuning_rennen: list[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Test ist je ein Tuning-Rennen, Training sind alle anderen Rennen."""
    for testrennen in sorted(tuning_rennen):
        yield _ein_rennen_als_test(runden, testrennen)


def aufteilungen_bewertung(runden: pd.DataFrame, tuning_rennen: list[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Test ist je ein Rennen, das kein Tuning-Rennen ist, Training sind alle anderen Rennen."""
    for testrennen in sorted(set(runden["race_id"]) - set(tuning_rennen)):
        yield _ein_rennen_als_test(runden, testrennen)


def einstellungen_des_gitters(gitter: dict | list[dict]) -> list[dict]:
    """Alle Einstellungen des Gitters; im Probelauf nur die erste."""
    einstellungen = list(ParameterGrid(gitter))
    return einstellungen[:1] if probelauf() else einstellungen


def einstellungen_bewerten(name: str, merkmale: np.ndarray, fahrer: np.ndarray, runden: pd.DataFrame,
                           tuning_rennen: list[str], gitter: dict | list[dict] | None = None,
                           prozesse: int = 1) -> pd.DataFrame:
    """Alle Einstellungen des Gitters über die Tuning-Rennen bewerten, die beste zuerst.

    prozesse verteilt die Aufteilungen auf mehrere Kerne; auf dem Server immer klein halten.
    Die Spalten der Tabelle (accuracy, top3, seconds) stehen so in results/tuning_*.csv.
    """
    zeilen = []
    for einstellung in einstellungen_des_gitters(GITTER[name] if gitter is None else gitter):
        startzeit = time.perf_counter()
        modell = modelle_erzeugen()[name].set_params(**einstellung)
        ergebnis = ueber_aufteilungen_bewerten(modell, merkmale, fahrer, list(aufteilungen_tuning(runden, tuning_rennen)),
                                               prozesse=prozesse)
        zeilen.append({**einstellung, "accuracy": ergebnis.genauigkeit, "top3": ergebnis.top3,
                       "seconds": time.perf_counter() - startzeit})
    return pd.DataFrame(zeilen).sort_values("accuracy", ascending=False, kind="stable").reset_index(drop=True)


def _csv_wert_umwandeln(wert):
    """Werte aus der CSV zurück in Python-Typen: '0.05' wird 0.05, 12.0 wird 12, 'sqrt' bleibt."""
    if isinstance(wert, str):
        try:
            wert = float(wert)
        except ValueError:
            return wert
    if isinstance(wert, (float, np.floating)) and float(wert).is_integer():
        return int(wert)
    return wert.item() if isinstance(wert, np.generic) else wert


def beste_einstellung(name: str, ergebnisordner: Path = ERGEBNISORDNER, praefix: str = "tuning_",
                      kennzahl: str = "accuracy") -> dict:
    """Beste Einstellung aus <praefix><name>.csv und dem Nachtrag <praefix><name>_ext.csv.

    KNN mit k=1 zählt nicht: Ein einzelner Nachbar gibt nur Wahrscheinlichkeiten 0 oder 1, also keine
    Rangfolge (Top-3 fällt auf 43 %), und reagiert auf jede verrauschte Runde.
    """
    dateien = [Path(ergebnisordner) / f"{praefix}{name}{endung}.csv" for endung in ("", "_ext")]
    tabelle = pd.concat([pd.read_csv(datei) for datei in dateien if datei.exists()], ignore_index=True)
    if "kneighborsclassifier__n_neighbors" in tabelle:
        tabelle = tabelle[tabelle["kneighborsclassifier__n_neighbors"] != 1]
    beste = tabelle.sort_values(kennzahl, ascending=False, kind="stable").iloc[0]
    # Spalten, die Ergebnisse beschreiben und keine Einstellung des Modells sind (Namen wie in den CSVs)
    keine_einstellung = {"accuracy", "top3", "seconds", "n_duels", "n_skipped", "mean_acc", "median_acc",
                         "share_above_0_6", "mean_auc", "chance", "mode"}
    return {spalte: _csv_wert_umwandeln(wert) for spalte, wert in beste.items()
            if spalte not in keine_einstellung and not pd.isna(wert)}


def modelle_mit_besten_einstellungen(praefix: str, ergebnisordner: Path = ERGEBNISORDNER,
                                     kennzahl: str = "accuracy", prozesse: int = 1) -> dict:
    """modelle_erzeugen() mit den besten Einstellungen aus <praefix><modell>.csv; ohne Datei bleibt der Standard."""
    modelle = modelle_erzeugen(prozesse=prozesse)
    for name, modell in modelle.items():
        if (Path(ergebnisordner) / f"{praefix}{name}.csv").exists():
            modell.set_params(**beste_einstellung(name, ergebnisordner, praefix, kennzahl))
    return modelle


def einstellungen_bewerten_stufe_a(name: str, runden: pd.DataFrame, tuning_rennen: list[str], modus: str,
                                   gitter: dict | list[dict] | None = None, prozesse: int = 1) -> pd.DataFrame:
    """Jede Einstellung auf den Duellen der Tuning-Rennen bewerten (mittlere Genauigkeit), die beste zuerst."""
    zeilen = []
    for einstellung in einstellungen_des_gitters(gitter_stufe_a(name, modus) if gitter is None else gitter):
        startzeit = time.perf_counter()
        modell = modelle_erzeugen()[name].set_params(**einstellung)
        tabelle = stufe_a_rechnen(runden, {name: modell}, modus, nur_testen=tuning_rennen, prozesse=prozesse)
        zusammenfassung = stufe_a_zusammenfassen(tabelle, modus)
        werte = (zusammenfassung.loc[name] if name in zusammenfassung.index
                 else pd.Series({"n_duels": 0, "mean_acc": np.nan, "mean_auc": np.nan}))
        zeilen.append({**einstellung, "mean_acc": werte["mean_acc"], "mean_auc": werte["mean_auc"],
                       "n_duels": int(werte["n_duels"]), "seconds": time.perf_counter() - startzeit})
    return pd.DataFrame(zeilen).sort_values("mean_acc", ascending=False, kind="stable").reset_index(drop=True)
