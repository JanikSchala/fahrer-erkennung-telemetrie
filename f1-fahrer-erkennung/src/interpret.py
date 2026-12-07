"""Interpretation: Lernkurve über Saisons, Wichtigkeit je Streckenabschnitt, LDA-Projektion und
die Zerlegung der Streuung eines Merkmals in Team, Fahrer und Runde."""
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.konstanten import KANAELE, MINDESTRUNDEN_JE_FAHRER, KENNZAHLEN, ZUFALLSSTARTWERT
from src.aufbereitung import geeignete_fahrer, merkmalsmatrix
from src.bewertung import anteil_unter_den_besten
from src.modelle import modelle_erzeugen


def learning_curve_by_seasons(df: pd.DataFrame, model_name: str, test_year: int = 2025,
                              min_laps: int = MINDESTRUNDEN_JE_FAHRER, skip_races: Iterable[str] = ()) -> pd.DataFrame:
    """Training auf den jüngsten 1, 2, 3 Saisons vor test_year, Test auf test_year.

    Dieselbe Klassenmenge in allen Zeilen: geeignete Fahrer, die im Testjahr und in der jüngsten
    Trainingssaison fahren. Rennen aus skip_races (Tuning-Rennen) sind nie im Test.
    """
    years = df["year"].to_numpy()
    in_year = lambda y: set(df.loc[years == y, "driver"])
    classes = sorted(set(geeignete_fahrer(df, min_laps)) & in_year(test_year) & in_year(test_year - 1))
    known = df["driver"].isin(classes).to_numpy()
    test = known & (years == test_year) & ~df["race_id"].isin(set(skip_races)).to_numpy()
    X_test, y_test = merkmalsmatrix(df[test]), df.loc[test, "driver"].to_numpy()

    rows = []
    for k in (1, 2, 3):
        first = test_year - k
        train = known & (years >= first) & (years < test_year)
        X_train, y_train = merkmalsmatrix(df[train]), df.loc[train, "driver"].to_numpy()
        model = clone(modelle_erzeugen()[model_name]).fit(X_train, y_train)
        rows.append(dict(n_train_seasons=k,
                         train_years=str(test_year - 1) if k == 1 else f"{first}-{test_year - 1}",
                         train_accuracy=float(np.mean(model.predict(X_train) == y_train)),
                         test_accuracy=float(np.mean(model.predict(X_test) == y_test)),
                         top3=anteil_unter_den_besten(model.predict_proba(X_test), model.classes_, y_test, anzahl=3),
                         chance=1 / len(classes), n_classes=len(classes),
                         n_train=int(train.sum()), n_test=int(test.sum()), model=model_name))
    return pd.DataFrame(rows)


def importance_by_section(importances: np.ndarray) -> pd.DataFrame:
    """Wichtigkeiten in der Reihenfolge von merkmalsspalten() als Tabelle: Kanal und Position auf der
    Runde (0 bis 1, relative Distanz); die Kennzahlen der ganzen Runde mit position = NaN."""
    imp = np.asarray(importances, dtype=float)
    grid = (len(imp) - len(KENNZAHLEN)) // len(KANAELE)
    channel = [ch for ch in KANAELE for _ in range(grid)] + list(KENNZAHLEN)
    position = list(np.tile(np.linspace(0, 1, grid), len(KANAELE))) + [np.nan] * len(KENNZAHLEN)
    return pd.DataFrame({"channel": channel, "position": position, "importance": imp})


def lda_projection(X: np.ndarray, y: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Runden auf die ersten LDA-Achsen projizieren (Skalierung und PCA wie im getunten LDA-Modell).
    Gibt die Koordinaten und den Anteil der Trennung zwischen den Klassen je Achse zurück."""
    pipe = make_pipeline(StandardScaler(), PCA(0.97, random_state=ZUFALLSSTARTWERT),
                         LinearDiscriminantAnalysis(n_components=n_components))
    Z = pipe.fit_transform(X, y)
    return Z, pipe[-1].explained_variance_ratio_[:n_components]


def variance_by_level(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Streuung je Merkmal zerlegt in: zwischen Teams im selben Rennen (team), zwischen Teamkollegen
    im selben Rennen (driver) und von Runde zu Runde (lap). Die drei Anteile ergeben zusammen 1.

    Erwartet Merkmale mit abgezogenem Rennmittel. Ein Merkmal, das am Auto hängt, streut zwischen
    Teams; eines, das am Fahrer hängt, auch zwischen Teamkollegen im selben Auto.
    """
    team_mean = df.groupby(["race_id", "team"])[list(columns)].transform("mean")
    driver_mean = df.groupby(["race_id", "team", "driver"])[list(columns)].transform("mean")
    x = df[list(columns)]
    parts = pd.DataFrame({
        "team": ((team_mean - x.mean()) ** 2).mean(),
        "driver": ((driver_mean - team_mean) ** 2).mean(),
        "lap": ((x - driver_mean) ** 2).mean(),
    })
    total = parts.sum(axis=1)
    return parts.div(total, axis=0).rename_axis("feature").reset_index()
