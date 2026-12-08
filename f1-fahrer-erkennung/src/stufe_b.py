"""Stufe B: alle Fahrer. Welcher von N Fahrern ist diese Runde gefahren?

Getestet wird nur auf Rennen, die keine Tuning-Rennen sind (nie_testen); im Training dürfen sie vorkommen.
Neben der Fahrer-Genauigkeit zählt die Team-Genauigkeit: Stimmt wenigstens das Team des vorhergesagten
Fahrers (in diesem Rennen)? Der Abstand zwischen beiden zeigt, wie viel das Modell nur am Auto erkennt.
Die Werte von Aufteilungsart und Merkmalsart stehen in den Namen der Ergebnisdateien und bleiben englisch.
"""
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupKFold

from src.aufbereitung import geeignete_fahrer, kontrollmatrix, merkmalsmatrix
from src.aufteilung import pruefe_keine_ueberschneidung
from src.bewertung import ueber_aufteilungen_bewerten, zufallsniveau
from src.konstanten import MINDESTRUNDEN_JE_FAHRER

# loro: je Rennen ein Test; group10: Rennen in 10 Gruppen; season: Training bis 2024, Test 2025
Aufteilungsart = Literal["loro", "group10", "season"]
# telemetry: Telemetrie-Merkmale; nuisance: nur die Kontrollmerkmale (Reifen, Zeiten, Speed-Traps, DRS)
Merkmalsart = Literal["telemetry", "nuisance"]
TESTJAHR = 2025


@dataclass
class ErgebnisStufeB:
    modell: str
    aufteilung: str
    merkmalsart: str
    genauigkeit: float
    top3: float
    team_genauigkeit: float
    ausgeglichene_genauigkeit: float   # Mittel der Erkennungsrate je Fahrer (jeder Fahrer zählt gleich)
    genauigkeit_im_team: float         # nur zwischen den Fahrern des eigenen Teams in diesem Rennen gewählt
    zufall: float
    anzahl_fahrer: int
    uebersprungen: int
    verwechslungen: pd.DataFrame       # Zeilen: wahrer Fahrer, Spalten: vorhergesagter Fahrer (Anzahl Runden)
    vorhersagen: pd.DataFrame          # je gewertete Testrunde: race_id, year, team, driver, pred, in_top3, pred_in_team

    # Spalten der Ergebnis-CSV (results/stage_b_*.csv), in dieser Reihenfolge
    SPALTEN = {"modell": "model", "aufteilung": "split", "merkmalsart": "use", "genauigkeit": "accuracy",
               "ausgeglichene_genauigkeit": "balanced_accuracy", "top3": "top3", "team_genauigkeit": "team_accuracy",
               "genauigkeit_im_team": "within_team_accuracy", "zufall": "chance", "anzahl_fahrer": "n_classes",
               "uebersprungen": "n_skipped"}


def aufteilungen_stufe_b(runden: pd.DataFrame, aufteilung: Aufteilungsart, nie_testen: Iterable[str] = ()
                         ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Training und Test als Zeilenpositionen; Rennen aus nie_testen sind nie im Test."""
    rennen = runden["race_id"].to_numpy()
    testbare_rennen = np.array(sorted(set(rennen) - set(nie_testen)))
    if aufteilung == "loro":
        aufteilungen = ((np.flatnonzero(rennen != testrennen), np.flatnonzero(rennen == testrennen))
                        for testrennen in testbare_rennen)
    elif aufteilung == "group10":
        testbare_zeilen = np.flatnonzero(np.isin(rennen, testbare_rennen))
        gruppen = GroupKFold(n_splits=min(10, len(testbare_rennen)))
        aufteilungen = ((np.setdiff1d(np.arange(len(runden)), testbare_zeilen[test]), testbare_zeilen[test])
                        for _, test in gruppen.split(testbare_zeilen, groups=rennen[testbare_zeilen]))
    elif aufteilung == "season":
        jahre = runden["year"].to_numpy()
        aufteilungen = iter([(np.flatnonzero(jahre < TESTJAHR),
                              np.flatnonzero((jahre == TESTJAHR) & np.isin(rennen, testbare_rennen)))])
    else:
        raise ValueError(aufteilung)
    for training, test in aufteilungen:
        pruefe_keine_ueberschneidung(runden, training, test)
        yield training, test


def _genauigkeit_im_team(vorhersagen: pd.DataFrame) -> float:
    """Anteil richtig, wenn nur zwischen den Fahrern des eigenen Teams im Rennen gewählt wird.

    Es zählen nur Teams mit mindestens zwei Fahrern im Rennen; mit einem ist die Wahl trivial.
    """
    zwei_fahrer = vorhersagen.groupby(["race_id", "team"])["driver"].transform("nunique") >= 2
    return float((vorhersagen.loc[zwei_fahrer, "pred_in_team"] == vorhersagen.loc[zwei_fahrer, "driver"]).mean())


def stufe_b_rechnen(runden: pd.DataFrame, modelle: dict[str, BaseEstimator], aufteilung: Aufteilungsart,
                    merkmalsart: Merkmalsart = "telemetry", mindestrunden: int = MINDESTRUNDEN_JE_FAHRER,
                    kanaele: tuple[str, ...] | None = None, nie_testen: Iterable[str] = (),
                    prozesse: int = 1, zusatz_training: pd.DataFrame | None = None) -> dict[str, ErgebnisStufeB]:
    """Alle Modelle auf den geeigneten Fahrern bewerten. merkmalsart="nuisance" nutzt nur die Kontrollmerkmale.

    zusatz_training: weitere Runden (z. B. Saisons 2018 bis 2021), die nur ins Training jeder Aufteilung kommen,
    nie in den Test; nur Runden der geeigneten Fahrer. Aufteilungen und Teamzuordnung bleiben wie ohne Zusatz.
    """
    runden = runden[runden["driver"].isin(geeignete_fahrer(runden, mindestrunden))].reset_index(drop=True)
    aufteilungen = list(aufteilungen_stufe_b(runden, aufteilung, nie_testen))
    alle_runden = runden
    if zusatz_training is not None:
        zusatz = zusatz_training[zusatz_training["driver"].isin(set(runden["driver"]))]
        zusatzzeilen = np.arange(len(runden), len(runden) + len(zusatz))
        alle_runden = pd.concat([runden, zusatz], ignore_index=True)
        aufteilungen = [(np.concatenate([training, zusatzzeilen]), test) for training, test in aufteilungen]
    merkmale = merkmalsmatrix(alle_runden, kanaele) if merkmalsart == "telemetry" else kontrollmatrix(alle_runden)
    fahrer = alle_runden["driver"].to_numpy()
    team_im_rennen = runden.groupby(["race_id", "driver"])["team"].first().to_dict()
    haeufigstes_team = runden.groupby("driver")["team"].agg(lambda teams: teams.mode().iloc[0]).to_dict()
    teamkollegen = runden.groupby(["race_id", "team"])["driver"].agg(lambda namen: sorted(set(namen))).to_dict()

    ergebnisse = {}
    for name, modell in modelle.items():
        bewertung = ueber_aufteilungen_bewerten(modell, merkmale, fahrer, aufteilungen, prozesse=prozesse)
        testrunden = runden.iloc[bewertung.testzeilen]
        vorhergesagtes_team = [team_im_rennen.get((rennen, vorhersage), haeufigstes_team[vorhersage])
                               for rennen, vorhersage in zip(testrunden["race_id"], bewertung.vorhergesagte_fahrer)]
        beste_drei = bewertung.klassen[np.argsort(-bewertung.wahrscheinlichkeiten, axis=1)[:, :3]]
        spalte_von = {klasse: i for i, klasse in enumerate(bewertung.klassen)}
        bester_im_team = [max(teamkollegen[(rennen, team)], key=lambda kollege: wahrscheinlichkeiten[spalte_von[kollege]])
                          for rennen, team, wahrscheinlichkeiten
                          in zip(testrunden["race_id"], testrunden["team"], bewertung.wahrscheinlichkeiten)]
        vorhersagen = pd.DataFrame({
            "race_id": testrunden["race_id"].to_numpy(), "year": testrunden["year"].to_numpy(),
            "team": testrunden["team"].to_numpy(), "driver": bewertung.wahre_fahrer,
            "pred": bewertung.vorhergesagte_fahrer,
            "in_top3": [wahr in drei for wahr, drei in zip(bewertung.wahre_fahrer, beste_drei)],
            "pred_in_team": bester_im_team})
        fahrer_im_training = np.unique(np.concatenate([fahrer[training] for training, _ in aufteilungen]))
        richtig = pd.Series(bewertung.wahre_fahrer == bewertung.vorhergesagte_fahrer)
        ergebnisse[name] = ErgebnisStufeB(
            modell=name, aufteilung=aufteilung, merkmalsart=merkmalsart,
            genauigkeit=bewertung.genauigkeit, top3=bewertung.top3,
            team_genauigkeit=float(np.mean(testrunden["team"].to_numpy() == np.array(vorhergesagtes_team))),
            ausgeglichene_genauigkeit=float(richtig.groupby(bewertung.wahre_fahrer).mean().mean()),
            genauigkeit_im_team=_genauigkeit_im_team(vorhersagen),
            zufall=zufallsniveau(bewertung.wahre_fahrer), anzahl_fahrer=len(fahrer_im_training),
            uebersprungen=bewertung.uebersprungen,
            verwechslungen=pd.crosstab(pd.Series(bewertung.wahre_fahrer, name="driver"),
                                       pd.Series(bewertung.vorhergesagte_fahrer, name="pred")),
            vorhersagen=vorhersagen)
    return ergebnisse


def ergebnistabelle(ergebnisse: dict[str, ErgebnisStufeB]) -> pd.DataFrame:
    """Eine Zeile je Ergebnis mit den Spalten der CSV, ohne Verwechslungsmatrix und Vorhersagen."""
    return pd.DataFrame([{spalte: getattr(ergebnis, feld) for feld, spalte in ErgebnisStufeB.SPALTEN.items()}
                         for ergebnis in ergebnisse.values()])
