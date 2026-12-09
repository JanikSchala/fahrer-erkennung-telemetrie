"""Bewertung über Aufteilungen nach Rennen: Genauigkeit, Top-3, Team-Genauigkeit und Zufallsniveau."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone

from src.konstanten import ZUFALLSSTARTWERT


def zufallsniveau(fahrer_im_test: np.ndarray) -> float:
    """Trefferquote beim Raten: 1 geteilt durch die Zahl der Fahrer, die im Test vorkommen."""
    return 1.0 / len(np.unique(fahrer_im_test))


def genauigkeit_haeufigster_fahrer(fahrer_im_training: np.ndarray, fahrer_im_test: np.ndarray) -> float:
    """Genauigkeit, wenn man immer den Fahrer rät, der im Training die meisten Runden hat."""
    fahrer, rundenzahl = np.unique(fahrer_im_training, return_counts=True)
    return float(np.mean(np.asarray(fahrer_im_test) == fahrer[np.argmax(rundenzahl)]))


def anteil_unter_den_besten(wahrscheinlichkeiten: np.ndarray, klassen: np.ndarray, wahre_fahrer: np.ndarray,
                            anzahl: int) -> float:
    """Anteil der Runden, deren wahrer Fahrer unter den anzahl wahrscheinlichsten Fahrern ist (Top-k)."""
    beste = np.asarray(klassen)[np.argsort(-wahrscheinlichkeiten, axis=1)[:, :anzahl]]
    return float(np.mean([fahrer in beste_der_runde for fahrer, beste_der_runde in zip(wahre_fahrer, beste)]))


def team_genauigkeit(wahre_fahrer: np.ndarray, vorhergesagte_fahrer: np.ndarray, team_von: dict[str, str]) -> float:
    """Anteil der Runden, bei denen wenigstens das Team des vorhergesagten Fahrers stimmt."""
    wahres_team = np.array([team_von.get(fahrer) for fahrer in wahre_fahrer])
    vorhergesagtes_team = np.array([team_von.get(fahrer) for fahrer in vorhergesagte_fahrer])
    return float(np.mean(wahres_team == vorhergesagtes_team))


@dataclass
class Bewertungsergebnis:
    wahre_fahrer: np.ndarray
    vorhergesagte_fahrer: np.ndarray
    wahrscheinlichkeiten: np.ndarray   # Spalten in der Reihenfolge von klassen
    klassen: np.ndarray                # alle Fahrer, die vorkommen, sortiert
    testzeilen: np.ndarray             # Zeilenpositionen der gewerteten Testrunden, aufsteigend
    uebersprungen: int                 # Testrunden, deren Fahrer im Training fehlte
    genauigkeit: float
    top3: float


def _eine_aufteilung_rechnen(modell, merkmale, fahrer, training, test, klassen):
    """Eine Aufteilung: Modell trainieren und die Testrunden bekannter Fahrer vorhersagen.

    Gibt (Testzeilen, Vorhersagen, Wahrscheinlichkeiten, Zahl der übersprungenen Runden) zurück.
    """
    spalte_von = {klasse: i for i, klasse in enumerate(klassen)}
    trainiert = clone(modell).fit(merkmale[training], fahrer[training])
    bekannt = np.isin(fahrer[test], trainiert.classes_)
    uebersprungen = int((~bekannt).sum())
    test = test[bekannt]
    if len(test) == 0:
        return None, None, None, uebersprungen
    spalten = [spalte_von[klasse] for klasse in trainiert.classes_]
    wahrscheinlichkeiten = np.zeros((len(test), len(klassen)))
    wahrscheinlichkeiten[:, spalten] = trainiert.predict_proba(merkmale[test])
    vorhersagen = trainiert.classes_[np.argmax(wahrscheinlichkeiten[:, spalten], axis=1)]
    return test, vorhersagen, wahrscheinlichkeiten, uebersprungen


def ueber_aufteilungen_bewerten(modell: BaseEstimator, merkmale: np.ndarray, fahrer: np.ndarray,
                                aufteilungen: Iterable[tuple[np.ndarray, np.ndarray]],
                                prozesse: int = 1) -> Bewertungsergebnis:
    """Das Modell für jede Aufteilung neu trainieren und alle Testrunden zusammen bewerten.

    Testrunden eines Fahrers, der im Training dieser Aufteilung fehlt, kann kein Modell richtig
    vorhersagen; sie werden nicht gewertet, nur gezählt (uebersprungen).
    prozesse > 1 rechnet die Aufteilungen parallel (joblib); das Ergebnis ist dasselbe wie mit prozesse=1.
    """
    fahrer = np.asarray(fahrer)
    klassen = np.unique(fahrer)
    teilergebnisse = Parallel(n_jobs=prozesse)(
        delayed(_eine_aufteilung_rechnen)(modell, merkmale, fahrer, training, test, klassen)
        for training, test in aufteilungen)
    uebersprungen = sum(teil[3] for teil in teilergebnisse)
    teilergebnisse = [teil for teil in teilergebnisse if teil[0] is not None]
    alle_testzeilen = np.concatenate([teil[0] for teil in teilergebnisse])
    reihenfolge = np.argsort(alle_testzeilen)
    testzeilen = alle_testzeilen[reihenfolge]
    vorhergesagte_fahrer = np.concatenate([teil[1] for teil in teilergebnisse])[reihenfolge]
    wahrscheinlichkeiten = np.vstack([teil[2] for teil in teilergebnisse])[reihenfolge]
    wahre_fahrer = fahrer[testzeilen]
    return Bewertungsergebnis(
        wahre_fahrer=wahre_fahrer, vorhergesagte_fahrer=vorhergesagte_fahrer,
        wahrscheinlichkeiten=wahrscheinlichkeiten, klassen=klassen, testzeilen=testzeilen,
        uebersprungen=uebersprungen, genauigkeit=float(np.mean(wahre_fahrer == vorhergesagte_fahrer)),
        top3=anteil_unter_den_besten(wahrscheinlichkeiten, klassen, wahre_fahrer, 3))


def genauigkeit_mit_mehrheit(vorhersagen: pd.DataFrame, runden_je_abstimmung: int | None,
                             wiederholungen: int = 200, startwert: int = ZUFALLSSTARTWERT) -> float:
    """Trefferquote, wenn k Runden desselben Fahrers im selben Rennen gemeinsam abstimmen.

    vorhersagen hat die Spalten race_id, driver (wahr) und pred (vorhergesagt), eine Zeile je Runde.
    Je Gruppe (Rennen, Fahrer) werden runden_je_abstimmung Runden ohne Zurücklegen gezogen; gewählt ist das
    am häufigsten vorhergesagte Kürzel, bei Gleichstand entscheidet das Los. Das wird wiederholungen-mal
    wiederholt. None nimmt alle Runden der Gruppe (dann ohne Ziehen). Gruppen mit zu wenig Runden fallen heraus.
    """
    zufall = np.random.default_rng(startwert)
    kuerzel, vorhersage_nummer = np.unique(vorhersagen["pred"], return_inverse=True)
    treffer = []
    for (_, wahrer_fahrer), zeilen in vorhersagen.groupby(["race_id", "driver"]).indices.items():
        stimmen_der_gruppe = vorhersage_nummer[zeilen]
        k = len(zeilen) if runden_je_abstimmung is None else runden_je_abstimmung
        if len(zeilen) < k:
            continue
        durchlaeufe = 1 if runden_je_abstimmung is None else wiederholungen
        gezogen = np.argsort(zufall.random((durchlaeufe, len(zeilen))), axis=1)[:, :k]
        stimmen = np.zeros((durchlaeufe, len(kuerzel)))
        np.add.at(stimmen, (np.arange(durchlaeufe)[:, None], stimmen_der_gruppe[gezogen]), 1)
        # Zufallszahl unter 1 entscheidet nur bei Gleichstand
        gewinner = kuerzel[np.argmax(stimmen + zufall.random(stimmen.shape), axis=1)]
        treffer.append(gewinner == wahrer_fahrer)
    return float(np.mean(np.concatenate(treffer))) if treffer else float("nan")      # keine Gruppe mit genug Runden
