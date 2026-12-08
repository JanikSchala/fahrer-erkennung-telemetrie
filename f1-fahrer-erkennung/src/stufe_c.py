"""Stufe C: Teamwechsler. Erkennt das Modell einen Fahrer im neuen Auto wieder?

Getestet wird auf den Runden des Wechslers im neuen Team. Trainiert wird ohne diese Runden (seine
Runden im alten Team bleiben drin) und ohne alle Runden der jeweils getesteten Rennen, damit der
neue Teamkollege nicht aus demselben Rennen im Training steckt (Testrennen in Gruppen, wie LORO).
Landet die Vorhersage beim Wechsler selbst, hat das Modell den Fahrer gelernt; landet sie bei den
Stammfahrern des neuen Teams, hat es das Auto gelernt.
"""
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning

from src.aufbereitung import merkmalsmatrix
from src.konstanten import rundenschwelle
from src.modelle import modelle_erzeugen

WECHSELSPALTEN = ["driver", "old_team", "new_team", "first_new_race", "n_laps_old", "n_laps_new"]


def teamwechsel_finden(runden: pd.DataFrame, mindestrunden: int = 100) -> pd.DataFrame:
    """Ein Eintrag je Wechsel in ein Team, für das der Fahrer vorher noch nie gefahren ist.

    Die Spalte team muss vereinheitlicht sein (dann zählen Umbenennungen nicht). Die Rückkehr in ein
    früheres Team ist kein Wechsel. Vor und nach dem Wechsel braucht der Fahrer je mindestens
    mindestrunden Runden (im Probelauf ein Fünftel). Spalten: driver, old_team, new_team, first_new_race, n_laps_old, n_laps_new.
    """
    wechsel = []
    team_je_rennen = (runden.groupby(["driver", "race_id"])["team"].first().reset_index()
                      .sort_values(["driver", "race_id"]))
    for fahrer, rennen_des_fahrers in team_je_rennen.groupby("driver"):
        bisherige_teams, aktuelles_team = set(), None
        for rennen, team in zip(rennen_des_fahrers["race_id"], rennen_des_fahrers["team"]):
            if aktuelles_team is not None and team != aktuelles_team and team not in bisherige_teams:
                seine_runden = runden["driver"] == fahrer
                wechsel.append(dict(
                    driver=fahrer, old_team=aktuelles_team, new_team=team, first_new_race=rennen,
                    n_laps_old=int((seine_runden & (runden["team"] == aktuelles_team)).sum()),
                    n_laps_new=int((seine_runden & (runden["team"] == team) & (runden["race_id"] >= rennen)).sum())))
            bisherige_teams.add(team)
            aktuelles_team = team
    tabelle = pd.DataFrame(wechsel, columns=WECHSELSPALTEN)
    schwelle = rundenschwelle(mindestrunden)
    tabelle = tabelle[(tabelle["n_laps_old"] >= schwelle) & (tabelle["n_laps_new"] >= schwelle)]
    return tabelle.sort_values("first_new_race", kind="stable").reset_index(drop=True)


def hat_team_gewechselt(runden: pd.DataFrame, vorgeschichte: pd.DataFrame, jahr: int) -> np.ndarray:
    """Je Runde: Fährt der Fahrer in einem anderen Team als in seinem letzten Rennen vor jahr?

    vorgeschichte liefert das letzte Team je Fahrer (Spalten driver, team, race_id, year). Fahrer ohne
    Rennen vor jahr gelten nicht als gewechselt. Ein Fahrer, der nur kurz woanders fährt und
    zurückkehrt, zählt nur in diesen Rennen als gewechselt.
    """
    vorher = vorgeschichte[vorgeschichte["year"] < jahr].sort_values("race_id")
    letztes_team = vorher.groupby("driver")["team"].last()
    team_davor = runden["driver"].map(letztes_team)
    return (team_davor.notna() & (runden["team"] != team_davor)).to_numpy()


def _haeufigste_vorhersagen(vorhersagen: np.ndarray, anzahl: int = 3) -> str:
    """Die anzahl häufigsten vorhergesagten Fahrer mit ihrem Anteil, z. B. "VER 40%, PER 30%, HAM 10%"."""
    anteile = pd.Series(vorhersagen).value_counts(normalize=True).head(anzahl)
    return ", ".join(f"{fahrer} {anteil:.0%}" for fahrer, anteil in anteile.items())


def _aufteilungen_eines_wechsels(runden: pd.DataFrame, wechsel, nie_testen: set,
                                 anzahl_gruppen: int | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Masken für Training und Test eines Wechsels.

    Test: die Runden des Wechslers im neuen Team (ohne Tuning-Rennen). Mit anzahl_gruppen werden die
    Testrennen reihum auf so viele Gruppen verteilt; je Gruppe fehlen im Training alle Runden dieser
    Rennen (auch die des neuen Teamkollegen am selben Tag), wie beim Leave-one-race-out.
    Mit anzahl_gruppen=None gibt es eine Gruppe, und trainiert wird auf allen übrigen Runden (frühere Variante).
    Die Runden des Wechslers im neuen Team sind nie im Training.
    """
    im_neuen_team = ((runden["driver"] == wechsel.driver) & (runden["team"] == wechsel.new_team)
                     & (runden["race_id"] >= wechsel.first_new_race)).to_numpy()
    rennen = runden["race_id"].to_numpy()
    test = im_neuen_team & ~np.isin(rennen, list(nie_testen))
    if anzahl_gruppen is None:
        return [(~im_neuen_team, test)]
    testrennen = sorted(set(rennen[test]))
    aufteilungen = []
    for gruppe in range(min(anzahl_gruppen, len(testrennen))):
        zurueckgehalten = np.isin(rennen, testrennen[gruppe::anzahl_gruppen])
        aufteilungen.append((~im_neuen_team & ~zurueckgehalten, test & zurueckgehalten))
    return aufteilungen


def _trainieren_und_vorhersagen(runden: pd.DataFrame, training: np.ndarray, test: np.ndarray,
                                modell: BaseEstimator, mindestrunden: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Trainieren (nur Fahrer mit mindestens mindestrunden Trainingsrunden) und die Testrunden vorhersagen.

    Gibt (Zeilenpositionen der Testrunden, Vorhersagen, Zahl der Fahrer im Training) zurück.
    """
    trainingsrunden = runden[training]
    rundenzahl = trainingsrunden["driver"].value_counts()
    trainingsrunden = trainingsrunden[trainingsrunden["driver"].isin(rundenzahl.index[rundenzahl >= rundenschwelle(mindestrunden)])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        trainiert = clone(modell).fit(merkmalsmatrix(trainingsrunden), trainingsrunden["driver"].to_numpy())
    return (np.flatnonzero(test), trainiert.predict(merkmalsmatrix(runden[test])),
            trainingsrunden["driver"].nunique())


def _wechsel_zusammenfassen(runden: pd.DataFrame, wechsel, modellname: str, testzeilen: np.ndarray,
                            vorhersagen: np.ndarray, zufall: float, anzahl_fahrer: int,
                            anzahl_gruppen: int | None) -> dict:
    """Anteile für einen Wechsel aus allen Vorhersagen seiner Testrunden (eine Zeile der Ergebnis-CSV)."""
    testrunden = runden.iloc[testzeilen]
    testrennen = set(testrunden["race_id"])
    neue_kollegen = set(runden.loc[(runden["team"] == wechsel.new_team) & runden["race_id"].isin(testrennen),
                                   "driver"]) - {wechsel.driver}
    rennen_im_alten_team = set(runden.loc[(runden["driver"] == wechsel.driver) & (runden["team"] == wechsel.old_team),
                                          "race_id"])
    alte_kollegen = set(runden.loc[(runden["team"] == wechsel.old_team) & runden["race_id"].isin(rennen_im_alten_team),
                                   "driver"]) - {wechsel.driver}
    alte_kollegen -= neue_kollegen

    als_er_selbst = vorhersagen == wechsel.driver
    als_neuer_kollege = np.isin(vorhersagen, list(neue_kollegen))
    als_alter_kollege = np.isin(vorhersagen, list(alte_kollegen))
    return dict(driver=wechsel.driver, old_team=wechsel.old_team, new_team=wechsel.new_team,
                first_new_race=wechsel.first_new_race, model=modellname, n_new_laps=len(testzeilen),
                share_as_driver=float(als_er_selbst.mean()), share_as_new_team_driver=float(als_neuer_kollege.mean()),
                share_as_old_team_mate=float(als_alter_kollege.mean()),
                share_other=float(1 - als_er_selbst.mean() - als_neuer_kollege.mean() - als_alter_kollege.mean()),
                chance=zufall, n_classes=anzahl_fahrer, race_folds=anzahl_gruppen if anzahl_gruppen is not None else 0,
                new_team_drivers=" ".join(sorted(neue_kollegen)), old_team_mates=" ".join(sorted(alte_kollegen)),
                top_preds=_haeufigste_vorhersagen(vorhersagen),
                pred_counts=" ".join(f"{fahrer}:{anzahl}" for fahrer, anzahl in pd.Series(vorhersagen).value_counts().items()))


def stufe_c_rechnen(runden: pd.DataFrame, modellname: str = "forest", mindestrunden: int = 100,
                    nie_testen: Iterable[str] = (), modell: BaseEstimator | None = None,
                    prozesse: int = 1, rennen_gruppen: int | None = 5) -> pd.DataFrame:
    """Je Wechsel die Anteile der Testrunden, die als der Fahrer selbst, als Fahrer des neuen Teams,
    als alter Teamkollege oder als jemand anderes vorhergesagt werden (Summe 1).

    Trainiert wird ohne die Runden des Wechslers im neuen Team und (mit rennen_gruppen) ohne alle Runden
    der jeweils getesteten Rennen, siehe _aufteilungen_eines_wechsels. Fahrer mit weniger als mindestrunden
    Trainingsrunden fallen aus dem Training. Rennen aus nie_testen (Tuning-Rennen) sind nie im Test.
    Die Anteile schließen sich aus: Wer zugleich alter Teamkollege und Fahrer des neuen Teams ist,
    zählt zum neuen Team. chance und n_classes sind über die Gruppen nach Testrunden gemittelt.
    prozesse rechnet alle Gruppen aller Wechsel parallel.
    """
    grundmodell = modell if modell is not None else modelle_erzeugen(prozesse=1)[modellname]
    alle_wechsel = list(teamwechsel_finden(runden, mindestrunden).itertuples(index=False))
    auftraege = [(nummer, training, test) for nummer, wechsel in enumerate(alle_wechsel)
                 for training, test in _aufteilungen_eines_wechsels(runden, wechsel, set(nie_testen), rennen_gruppen)]
    teilergebnisse = Parallel(n_jobs=prozesse)(
        delayed(_trainieren_und_vorhersagen)(runden, training, test, grundmodell, mindestrunden)
        for _, training, test in auftraege)
    zeilen = []
    for nummer, wechsel in enumerate(alle_wechsel):
        teile = [teil for (auftrag_nummer, _, _), teil in zip(auftraege, teilergebnisse) if auftrag_nummer == nummer]
        testzeilen = np.concatenate([teil[0] for teil in teile])
        vorhersagen = np.concatenate([teil[1] for teil in teile])
        reihenfolge = np.argsort(testzeilen)
        testrunden_je_teil = np.array([len(teil[0]) for teil in teile])
        fahrer_je_teil = np.array([teil[2] for teil in teile])
        zeilen.append(_wechsel_zusammenfassen(
            runden, wechsel, modellname, testzeilen[reihenfolge], vorhersagen[reihenfolge],
            float(np.average(1 / fahrer_je_teil, weights=testrunden_je_teil)),
            int(round(np.average(fahrer_je_teil, weights=testrunden_je_teil))), rennen_gruppen))
    return pd.DataFrame(zeilen)
