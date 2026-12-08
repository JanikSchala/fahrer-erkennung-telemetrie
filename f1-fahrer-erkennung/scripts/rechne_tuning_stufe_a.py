"""Tuning für Stufe A auf den Duellen der Tuning-Rennen.

Aufruf: python -m scripts.rechne_tuning_stufe_a same_race_halves|loro [modell ...] [--prozesse 8] [--nachtrag]

Schreibt results/tuning_stage_a_<modus>_<modell>.csv (vorhandene bleiben, --neu-rechnen erzwingt es).
Die Rechnung steckt in tuning_stufe_a, die auch das Bericht-Notebook aufruft.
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


def tuning_stufe_a(modus, modellnamen=None, nachtrag=False, prozesse=8, neu_rechnen=False) -> None:
    """Einstellungen für Stufe A (modus same_race_halves oder loro) auf den Duellen der Tuning-Rennen bewerten.

    Ohne modellnamen alle Modelle (beim Nachtrag die des Nachtrag-Gitters). Vorhandene Dateien bleiben.
    """
    if modus not in ("same_race_halves", "loro"):
        raise ValueError(f"unbekannter Modus {modus}")
    prozesse = max(1, min(prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    if modellnamen is None:
        modellnamen = list(GITTER_STUFE_A_NACHTRAG[modus]) if nachtrag else REIHENFOLGE

    runden = aufbereiten(merkmale_laden())
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    print(f"{modus}: {len(runden)} Runden, {len(tuning_rennen)} Tuning-Rennen, prozesse={prozesse}", flush=True)
    for name in modellnamen:
        if name not in GITTER_STUFE_A:
            raise ValueError(f"{name} steht nicht im Gitter")
        gitter = GITTER_STUFE_A_NACHTRAG[modus][name] if nachtrag else None
        endung = "_ext" if nachtrag else ""
        tabelle = zwischengespeichert(
            ERGEBNISORDNER / f"tuning_stage_a_{modus}_{name}{endung}.csv",
            lambda: einstellungen_bewerten_stufe_a(name, runden, tuning_rennen, modus, gitter=gitter, prozesse=prozesse),
            neu_rechnen=neu_rechnen)
        print(f"\n== {name} ==\n{tabelle.head(5).round(3).to_string()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("modus", choices=["same_race_halves", "loro"])
    parser.add_argument("modelle", nargs="*", default=None, help="ohne Angabe alle Modelle")
    parser.add_argument("--prozesse", type=int, default=8)
    parser.add_argument("--nachtrag", action="store_true", help="Nachtrag GITTER_STUFE_A_NACHTRAG[modus]")
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    tuning_stufe_a(argumente.modus, argumente.modelle or None, nachtrag=argumente.nachtrag,
                   prozesse=argumente.prozesse, neu_rechnen=argumente.neu_rechnen)


if __name__ == "__main__":
    main()
