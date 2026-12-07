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

from src.aufbereitung import geeignete_fahrer, merkmalsmatrix
from src.bewertung import anteil_unter_den_besten
from src.konstanten import KANAELE, KENNZAHLEN, MINDESTRUNDEN_JE_FAHRER, ZUFALLSSTARTWERT
from src.modelle import modelle_erzeugen


def lernkurve_ueber_saisons(runden: pd.DataFrame, modellname: str, testjahr: int = 2025,
                            mindestrunden: int = MINDESTRUNDEN_JE_FAHRER,
                            nie_testen: Iterable[str] = ()) -> pd.DataFrame:
    """Training auf den jüngsten 1, 2 und 3 Saisons vor testjahr, Test auf testjahr.

    Alle Zeilen haben dieselben Fahrer: geeignete Fahrer, die im Testjahr und in der jüngsten
    Trainingssaison fahren. Rennen aus nie_testen (Tuning-Rennen) sind nie im Test.
    """
    jahre = runden["year"].to_numpy()

    def fahrer_im_jahr(jahr):
        return set(runden.loc[jahre == jahr, "driver"])

    klassen = sorted(set(geeignete_fahrer(runden, mindestrunden)) & fahrer_im_jahr(testjahr)
                     & fahrer_im_jahr(testjahr - 1))
    bekannt = runden["driver"].isin(klassen).to_numpy()
    test = bekannt & (jahre == testjahr) & ~runden["race_id"].isin(set(nie_testen)).to_numpy()
    merkmale_test, fahrer_test = merkmalsmatrix(runden[test]), runden.loc[test, "driver"].to_numpy()

    zeilen = []
    for anzahl_saisons in (1, 2, 3):
        erstes_jahr = testjahr - anzahl_saisons
        training = bekannt & (jahre >= erstes_jahr) & (jahre < testjahr)
        merkmale_training, fahrer_training = merkmalsmatrix(runden[training]), runden.loc[training, "driver"].to_numpy()
        modell = clone(modelle_erzeugen()[modellname]).fit(merkmale_training, fahrer_training)
        zeilen.append(dict(
            n_train_seasons=anzahl_saisons,
            train_years=str(testjahr - 1) if anzahl_saisons == 1 else f"{erstes_jahr}-{testjahr - 1}",
            train_accuracy=float(np.mean(modell.predict(merkmale_training) == fahrer_training)),
            test_accuracy=float(np.mean(modell.predict(merkmale_test) == fahrer_test)),
            top3=anteil_unter_den_besten(modell.predict_proba(merkmale_test), modell.classes_, fahrer_test, anzahl=3),
            chance=1 / len(klassen), n_classes=len(klassen),
            n_train=int(training.sum()), n_test=int(test.sum()), model=modellname))
    return pd.DataFrame(zeilen)


def wichtigkeit_je_abschnitt(wichtigkeiten: np.ndarray) -> pd.DataFrame:
    """Wichtigkeiten in der Reihenfolge von merkmalsspalten() als Tabelle mit Kanal und Position auf der
    Runde (0 bis 1, relative Distanz). Die Kennzahlen der ganzen Runde haben position = NaN.
    Spalten: channel, position, importance."""
    wichtigkeiten = np.asarray(wichtigkeiten, dtype=float)
    rasterpunkte = (len(wichtigkeiten) - len(KENNZAHLEN)) // len(KANAELE)
    kanal = [name for name in KANAELE for _ in range(rasterpunkte)] + list(KENNZAHLEN)
    position = list(np.tile(np.linspace(0, 1, rasterpunkte), len(KANAELE))) + [np.nan] * len(KENNZAHLEN)
    return pd.DataFrame({"channel": kanal, "position": position, "importance": wichtigkeiten})


def lda_projektion(merkmale: np.ndarray, fahrer: np.ndarray, anzahl_achsen: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Runden auf die ersten LDA-Achsen projizieren (Skalierung und PCA wie im getunten LDA-Modell).

    Gibt die Koordinaten und je Achse den Anteil an der Trennung der Fahrer zurück.
    """
    pipeline = make_pipeline(StandardScaler(), PCA(0.97, random_state=ZUFALLSSTARTWERT),
                             LinearDiscriminantAnalysis(n_components=anzahl_achsen))
    koordinaten = pipeline.fit_transform(merkmale, fahrer)
    return koordinaten, pipeline[-1].explained_variance_ratio_[:anzahl_achsen]


def streuung_nach_ebene(runden: pd.DataFrame, spalten: Sequence[str]) -> pd.DataFrame:
    """Streuung je Merkmal, zerlegt in: zwischen Teams im selben Rennen (team), zwischen Teamkollegen
    im selben Rennen (driver) und von Runde zu Runde (lap). Die drei Anteile ergeben zusammen 1.

    Erwartet Merkmale mit abgezogenem Rennmittel. Ein Merkmal, das am Auto hängt, streut zwischen
    Teams; eines, das am Fahrer hängt, auch zwischen Teamkollegen im selben Auto.
    """
    spalten = list(spalten)
    teammittel = runden.groupby(["race_id", "team"])[spalten].transform("mean")
    fahrermittel = runden.groupby(["race_id", "team", "driver"])[spalten].transform("mean")
    werte = runden[spalten]
    anteile = pd.DataFrame({
        "team": ((teammittel - werte.mean()) ** 2).mean(),
        "driver": ((fahrermittel - teammittel) ** 2).mean(),
        "lap": ((werte - fahrermittel) ** 2).mean(),
    })
    gesamt = anteile.sum(axis=1)
    return anteile.div(gesamt, axis=0).rename_axis("feature").reset_index()
