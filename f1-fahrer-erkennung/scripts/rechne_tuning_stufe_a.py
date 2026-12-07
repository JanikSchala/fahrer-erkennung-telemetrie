"""Tuning für Stufe A auf den Duellen der Tuning-Rennen.

Aufruf: python -m scripts.rechne_tuning_stufe_a same_race_halves|loro [modell ...] [--prozesse 8] [--nachtrag]

Schreibt results/tuning_stage_a_<modus>_<modell>.csv (vorhandene bleiben, --neu-rechnen erzwingt es).
"""
import argparse
import warnings

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden
from src.einstellungen_waehlen import (GITTER_STUFE_A, GITTER_STUFE_A_NACHTRAG, einstellungen_bewerten_stufe_a,
                                       tuning_rennen_waehlen)
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
REIHENFOLGE = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("modus", choices=["same_race_halves", "loro"])
    parser.add_argument("modelle", nargs="*", default=REIHENFOLGE)
    parser.add_argument("--prozesse", type=int, default=8)
    parser.add_argument("--nachtrag", action="store_true", help="Nachtrag GITTER_STUFE_A_NACHTRAG[modus]")
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    prozesse = max(1, min(argumente.prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")

    runden = aufbereiten(merkmale_laden())
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    print(f"{argumente.modus}: {len(runden)} Runden, {len(tuning_rennen)} Tuning-Rennen, prozesse={prozesse}", flush=True)
    modellnamen = list(GITTER_STUFE_A_NACHTRAG[argumente.modus]) if argumente.nachtrag else argumente.modelle
    for name in modellnamen:
        assert name in GITTER_STUFE_A, name
        gitter = GITTER_STUFE_A_NACHTRAG[argumente.modus][name] if argumente.nachtrag else None
        endung = "_ext" if argumente.nachtrag else ""
        tabelle = zwischengespeichert(
            ERGEBNISORDNER / f"tuning_stage_a_{argumente.modus}_{name}{endung}.csv",
            lambda: einstellungen_bewerten_stufe_a(name, runden, tuning_rennen, argumente.modus,
                                                   gitter=gitter, prozesse=prozesse),
            neu_rechnen=argumente.neu_rechnen)
        print(f"\n== {name} ==\n{tabelle.head(5).round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
