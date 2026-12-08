"""Rechnungen für Notebook 06 auf dem Server. Aufruf: python -m scripts.rechne_interpretation [abschnitt ...] [--prozesse 9]

Abschnitte:
  importance  Random Forest (getunte Einstellungen) auf allen geeigneten Fahrern und allen Rennen, drei Ziele:
              Fahrer, Team, Fahrer auf teamrelativen Merkmalen -> results/importance_forest.csv
  lasso       L1-Regression auf allen geeigneten Fahrern -> results/lasso_coef.csv (je Merkmal) und
              results/lasso_coef_by_driver.csv (je Fahrer und Merkmal; Koeffizienten auf standardisierten Merkmalen)
  curve       Lernkurve über 1, 2, 3 Saisons, Test 2025 ohne Tuning-Rennen, LDA und L2 -> results/learning_curve.csv
  projection  LDA-Projektion aller Runden der geeigneten Fahrer -> results/lda_projection.csv
Fertiges wird nicht neu gerechnet. Höchstens 9 Prozesse (15 % des Servers, Vorgabe Janik).
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix, teamrelative_merkmale
from src.einstellungen_waehlen import tuning_rennen_waehlen
from src.interpretation import lda_projektion, lernkurve_ueber_saisons, wichtigkeit_je_abschnitt
from src.konstanten import ERGEBNISORDNER
from src.modelle import modelle_erzeugen

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ABSCHNITTE = ["importance", "lasso", "curve", "projection"]


def wichtigkeit_rechnen(runden, teamrelative_runden, prozesse):
    """Wichtigkeit je Merkmal im Random Forest für drei Ziele: Fahrer, Team und Fahrer ohne das Auto."""
    random_forest = modelle_erzeugen(prozesse=prozesse)["forest"]
    tabelle = None
    for ziel_name, daten, zielspalte in (("driver", runden, "driver"), ("team", runden, "team"),
                                         ("teamrel", teamrelative_runden, "driver")):
        startzeit = time.perf_counter()
        trainiert = clone(random_forest).fit(merkmalsmatrix(daten), daten[zielspalte].to_numpy())
        spalte = f"importance_{ziel_name}"
        wichtigkeit = wichtigkeit_je_abschnitt(trainiert.feature_importances_).rename(columns={"importance": spalte})
        tabelle = wichtigkeit if tabelle is None else tabelle.assign(**{spalte: wichtigkeit[spalte]})
        print(f"  importance/{ziel_name}: {time.perf_counter() - startzeit:.0f} s", flush=True)
    return tabelle


def lasso_rechnen(runden):
    """L1-Regression: wie viele Fahrer ein Merkmal nutzen und wie stark (Übersicht und je Fahrer)."""
    trainiert = modelle_erzeugen()["logreg_l1"].fit(merkmalsmatrix(runden), runden["driver"].to_numpy())
    koeffizienten = trainiert[-1].coef_          # Fahrer x Merkmale, auf standardisierten Merkmalen
    abschnitte = wichtigkeit_je_abschnitt(np.zeros(koeffizienten.shape[1]))[["channel", "position"]]
    uebersicht = abschnitte.assign(n_nonzero=(koeffizienten != 0).sum(axis=0), mean_abs=np.abs(koeffizienten).mean(axis=0))
    je_fahrer = pd.DataFrame(koeffizienten.T, columns=trainiert.classes_)
    return uebersicht, pd.concat([abschnitte, je_fahrer], axis=1)


DATEI_JE_ABSCHNITT = {"importance": "importance_forest.csv", "lasso": "lasso_coef.csv", "curve": "learning_curve.csv",
                      "projection": "lda_projection.csv"}


def interpretation_abschnitt(abschnitt, prozesse=9) -> None:
    """Einen Abschnitt für Notebook 06 rechnen und speichern; liegt seine Datei schon vor, nichts tun."""
    if abschnitt not in DATEI_JE_ABSCHNITT:
        raise ValueError(f"unbekannter Abschnitt {abschnitt}")
    if (ERGEBNISORDNER / DATEI_JE_ABSCHNITT[abschnitt]).exists():
        print(f"  {abschnitt}: vorhanden", flush=True)
        return
    prozesse = max(1, min(prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    tuning_rennen = tuning_rennen_waehlen(alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))])
    runden = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    print(f"{abschnitt}: {len(runden)} Runden, {runden['driver'].nunique()} Fahrer", flush=True)
    startzeit = time.perf_counter()
    if abschnitt == "importance":
        teamrelative_runden = teamrelative_merkmale(alle_runden, geeignete_fahrer(alle_runden))
        wichtigkeit_rechnen(runden, teamrelative_runden, prozesse).to_csv(
            ERGEBNISORDNER / "importance_forest.csv", index=False)
    elif abschnitt == "lasso":
        uebersicht, je_fahrer = lasso_rechnen(runden)
        je_fahrer.to_csv(ERGEBNISORDNER / "lasso_coef_by_driver.csv", index=False)
        uebersicht.to_csv(ERGEBNISORDNER / "lasso_coef.csv", index=False)
    elif abschnitt == "curve":
        pd.concat([lernkurve_ueber_saisons(alle_runden, modellname, nie_testen=tuning_rennen)
                   for modellname in ("lda", "logreg_l2")],
                  ignore_index=True).to_csv(ERGEBNISORDNER / "learning_curve.csv", index=False)
    else:                                              # projection
        koordinaten, anteile = lda_projektion(merkmalsmatrix(runden), runden["driver"].to_numpy())
        runden[["race_id", "year", "driver", "team"]].assign(
            z1=koordinaten[:, 0], z2=koordinaten[:, 1], explained_1=anteile[0], explained_2=anteile[1]).to_csv(
            ERGEBNISORDNER / "lda_projection.csv", index=False)
    print(f"  {abschnitt}: fertig, {time.perf_counter() - startzeit:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("abschnitte", nargs="*", default=ABSCHNITTE)
    parser.add_argument("--prozesse", type=int, default=16)
    argumente = parser.parse_args()
    for abschnitt in argumente.abschnitte:
        interpretation_abschnitt(abschnitt, prozesse=argumente.prozesse)


if __name__ == "__main__":
    main()
