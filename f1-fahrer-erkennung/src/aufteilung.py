"""Aufteilung in Training und Test nach Rennen oder Saison, nie zufällig über einzelne Runden.

Alle Funktionen geben Zeilenpositionen zurück (0 bis Anzahl Runden − 1), nicht den Index der Tabelle.
"""
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def pruefe_keine_ueberschneidung(runden: pd.DataFrame, training: np.ndarray, test: np.ndarray) -> None:
    """Bricht mit AssertionError ab, wenn Training und Test eine Zeile oder ein Rennen gemeinsam haben."""
    assert not set(training) & set(test), "Training und Test überlappen in Zeilen"
    rennen = runden["race_id"].to_numpy()
    gemeinsame_rennen = set(rennen[training]) & set(rennen[test])
    assert not gemeinsame_rennen, f"Rennen in Training und Test: {sorted(gemeinsame_rennen)[:5]}"


def je_rennen_ein_test(runden: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-race-out: Jedes Rennen ist einmal der Test, trainiert wird auf allen anderen."""
    rennen = runden["race_id"].to_numpy()
    for testrennen in sorted(set(rennen)):
        test = np.flatnonzero(rennen == testrennen)
        training = np.flatnonzero(rennen != testrennen)
        pruefe_keine_ueberschneidung(runden, training, test)
        yield training, test


def rennen_in_gruppen(runden: pd.DataFrame, anzahl_gruppen: int = 10) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Die Rennen auf anzahl_gruppen Gruppen verteilen; jede Gruppe ist einmal der Test.

    Ein Rennen liegt immer vollständig in genau einer Gruppe.
    """
    rennen = runden["race_id"].to_numpy()
    for training, test in GroupKFold(n_splits=anzahl_gruppen).split(np.zeros(len(runden)), groups=rennen):
        pruefe_keine_ueberschneidung(runden, training, test)
        yield training, test


def nach_saison(runden: pd.DataFrame, trainingsjahre: Sequence[int], testjahr: int) -> tuple[np.ndarray, np.ndarray]:
    """Training auf den Saisons in trainingsjahre, Test auf der Saison testjahr."""
    jahre = runden["year"].to_numpy()
    training = np.flatnonzero(np.isin(jahre, list(trainingsjahre)))
    test = np.flatnonzero(jahre == testjahr)
    pruefe_keine_ueberschneidung(runden, training, test)
    return training, test
