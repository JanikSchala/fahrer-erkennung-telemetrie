"""Stufe A: Teamkollegen. Gleiches Auto, gleiche Strecke, gleiches Rennen; nur der Fahrer ist ein anderer.

Jedes Duell (zwei Fahrer eines Teams in einem Rennen) ist eine Frage mit zwei Antworten: Welcher der
beiden fuhr die Runde? Es gibt zwei Modi:
- same_race_halves: Training auf der ersten Rennhälfte, Test auf der zweiten (dasselbe Rennen, Obergrenze).
- loro: Training auf den anderen Rennen derselben Saison, in denen die beiden Teamkollegen waren,
  Test auf diesem Rennen. Braucht mindestens 3 solcher Rennen (dieses eingeschlossen).
Die Namen der Modi stehen auch in den Namen der Ergebnisdateien und bleiben deshalb englisch.
"""
from itertools import combinations
from typing import Iterable, Literal, NamedTuple

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from src.aufbereitung import merkmalsmatrix
from src.konstanten import rundenschwelle

Modus = Literal["same_race_halves", "loro"]
MINDEST_GEMEINSAME_RENNEN = 3


class Duell(NamedTuple):
    rennen: str
    jahr: int
    team: str
    fahrer_a: str
    fahrer_b: str

    # Spaltennamen in der Ergebnistabelle (results/stage_a_*.csv), in dieser Reihenfolge
    SPALTEN = {"rennen": "race_id", "jahr": "year", "team": "team", "fahrer_a": "driver_a", "fahrer_b": "driver_b"}


ERGEBNISSPALTEN = ["model", "accuracy", "auc", "n_test", "status"]


def teamkollegen_paare(runden: pd.DataFrame, mindestrunden: int = 8) -> list[Duell]:
    """Alle Paare von Fahrern desselben Teams im selben Rennen, jeder mit mindestens mindestrunden Runden
    (im Probelauf ein Fünftel)."""
    rundenzahl = runden.groupby(["race_id", "year", "team", "driver"]).size()
    rundenzahl = rundenzahl[rundenzahl >= rundenschwelle(mindestrunden)]
    duelle = []
    for (rennen, jahr, team), gruppe in rundenzahl.groupby(level=["race_id", "year", "team"]):
        fahrer = sorted(gruppe.index.get_level_values("driver"))
        duelle += [Duell(rennen, int(jahr), team, fahrer_a, fahrer_b) for fahrer_a, fahrer_b in combinations(fahrer, 2)]
    return duelle


def _duell_aufteilen(duell: Duell, rennen: np.ndarray, fahrer: np.ndarray, rundennummern: np.ndarray,
                     modus: Modus, gemeinsame_rennen: dict) -> tuple[np.ndarray, np.ndarray] | str:
    """Zeilenpositionen für Training und Test eines Duells, oder der Grund, warum es übersprungen wird."""
    paar = (fahrer == duell.fahrer_a) | (fahrer == duell.fahrer_b)
    in_diesem_rennen = paar & (rennen == duell.rennen)
    if modus == "same_race_halves":
        mitte = np.median(rundennummern[in_diesem_rennen])
        return (np.flatnonzero(in_diesem_rennen & (rundennummern <= mitte)),
                np.flatnonzero(in_diesem_rennen & (rundennummern > mitte)))
    andere_rennen = gemeinsame_rennen[(duell.jahr, duell.team, duell.fahrer_a, duell.fahrer_b)] - {duell.rennen}
    if len(andere_rennen) + 1 < MINDEST_GEMEINSAME_RENNEN:
        return "zu wenige gemeinsame Rennen"
    return np.flatnonzero(paar & np.isin(rennen, list(andere_rennen))), np.flatnonzero(in_diesem_rennen)


def _duell_rechnen(modelle: dict[str, BaseEstimator], merkmale_training, fahrer_training,
                   merkmale_test, fahrer_test, fahrer_b: str) -> list[dict]:
    """Jedes Modell auf einem Duell trainieren und testen; eine Ergebniszeile je Modell."""
    zeilen = []
    for name, modell in modelle.items():
        try:
            with warnings.catch_warnings():          # parallele Prozesse erben keine Warnfilter
                warnings.simplefilter("ignore", ConvergenceWarning)
                trainiert = clone(modell).fit(merkmale_training, fahrer_training)
            wahrscheinlichkeit_b = trainiert.predict_proba(merkmale_test)[:, list(trainiert.classes_).index(fahrer_b)]
            vorhersage = trainiert.predict(merkmale_test)
        except ValueError as fehler:                 # z. B. mehr Nachbarn als Trainingsrunden
            zeilen.append({"model": name, "accuracy": np.nan, "auc": np.nan, "n_test": len(fahrer_test),
                           "status": f"Fehler: {str(fehler)[:80]}"})
            continue
        auc = (roc_auc_score(fahrer_test == fahrer_b, wahrscheinlichkeit_b)
               if len(np.unique(fahrer_test)) == 2 else np.nan)
        zeilen.append({"model": name, "accuracy": float(np.mean(vorhersage == fahrer_test)), "auc": auc,
                       "n_test": len(fahrer_test), "status": "ok"})
    return zeilen


def stufe_a_rechnen(runden: pd.DataFrame, modelle: dict[str, BaseEstimator], modus: Modus,
                    nie_testen: Iterable[str] = (), nur_testen: Iterable[str] | None = None,
                    mindestrunden: int = 8, prozesse: int = 1) -> pd.DataFrame:
    """Eine Zeile je Duell und Modell mit den Spalten race_id, year, team, driver_a, driver_b, model,
    accuracy, auc, n_test, status. Duelle, die sich nicht rechnen lassen, stehen mit status != 'ok' und NaN drin.

    nie_testen: Rennen, die nie getestet werden (z. B. die Tuning-Rennen); im Training von loro dürfen
    sie vorkommen. nur_testen: wenn gesetzt, nur Duelle dieser Rennen testen (Tuning).
    prozesse verteilt die Duelle auf mehrere Kerne.
    """
    runden = runden.reset_index(drop=True)
    merkmale = merkmalsmatrix(runden)
    rennen, fahrer, rundennummern = (runden[spalte].to_numpy() for spalte in ("race_id", "driver", "lap_number"))
    alle_duelle = teamkollegen_paare(runden, mindestrunden)
    gemeinsame_rennen: dict = {}
    for duell in alle_duelle:
        gemeinsame_rennen.setdefault((duell.jahr, duell.team, duell.fahrer_a, duell.fahrer_b), set()).add(duell.rennen)
    ausgelassen = set(nie_testen)
    duelle = [duell for duell in alle_duelle if duell.rennen not in ausgelassen]
    if nur_testen is not None:
        testrennen = set(nur_testen)
        duelle = [duell for duell in duelle if duell.rennen in testrennen]

    auftraege, ergebnisse = [], {}
    for nummer, duell in enumerate(duelle):
        aufteilung = _duell_aufteilen(duell, rennen, fahrer, rundennummern, modus, gemeinsame_rennen)
        if isinstance(aufteilung, str):
            ergebnisse[nummer] = [{"model": name, "accuracy": np.nan, "auc": np.nan, "n_test": 0, "status": aufteilung}
                                  for name in modelle]
            continue
        training, test = aufteilung
        if len(np.unique(fahrer[training])) < 2 or len(test) == 0:
            ergebnisse[nummer] = [{"model": name, "accuracy": np.nan, "auc": np.nan, "n_test": len(test),
                                   "status": "eine Klasse fehlt"} for name in modelle]
            continue
        auftraege.append((nummer, delayed(_duell_rechnen)(modelle, merkmale[training], fahrer[training],
                                                           merkmale[test], fahrer[test], duell.fahrer_b)))
    erledigt = Parallel(n_jobs=prozesse)(auftrag for _, auftrag in auftraege)
    ergebnisse.update({nummer: zeilen for (nummer, _), zeilen in zip(auftraege, erledigt)})

    tabelle = [{**{Duell.SPALTEN[feld]: wert for feld, wert in duell._asdict().items()}, **zeile}
               for nummer, duell in enumerate(duelle) for zeile in ergebnisse[nummer]]
    return pd.DataFrame(tabelle, columns=list(Duell.SPALTEN.values()) + ERGEBNISSPALTEN)


def stufe_a_zusammenfassen(tabelle: pd.DataFrame, modus: str) -> pd.DataFrame:
    """Je Modell: n_duels, n_skipped, mean_acc, median_acc, share_above_0_6, mean_auc, chance=0.5, mode."""
    gerechnet = tabelle[tabelle["status"] == "ok"]
    if gerechnet.empty:
        return pd.DataFrame()
    zusammenfassung = gerechnet.groupby("model").agg(
        n_duels=("accuracy", "size"), mean_acc=("accuracy", "mean"), median_acc=("accuracy", "median"),
        share_above_0_6=("accuracy", lambda genauigkeit: float(np.mean(genauigkeit > 0.6))),
        mean_auc=("auc", "mean"))
    zusammenfassung.insert(1, "n_skipped", tabelle[tabelle["status"] != "ok"].groupby("model").size()
                           .reindex(zusammenfassung.index, fill_value=0))
    zusammenfassung["chance"] = 0.5
    zusammenfassung["mode"] = modus
    return zusammenfassung
