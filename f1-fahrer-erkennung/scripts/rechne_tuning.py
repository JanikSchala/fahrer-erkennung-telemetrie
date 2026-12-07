"""Tuning der Einstellungen auf den Tuning-Rennen (Daten von Stufe B).

Aufruf: python -m scripts.rechne_tuning [modell ...] [--prozesse 4] [--kontrollmodell] [--teamrelativ] [--nachtrag]

Schreibt results/tuning_<modell>.csv. Vorhandene Dateien werden nicht neu gerechnet, --neu-rechnen erzwingt es.
Nutzt höchstens HOECHSTENS_PROZESSE Prozesse je Lauf (der Server wird geteilt).
"""
import argparse
import warnings

from src.aufbereitung import aufbereiten, geeignete_fahrer, kontrollmatrix, merkmale_laden, merkmalsmatrix, teamrelative_merkmale
from src.einstellungen_waehlen import (GITTER, GITTER_KONTROLLMODELL, GITTER_NACHTRAG, einstellungen_bewerten,
                                       tuning_rennen_waehlen)
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
REIHENFOLGE = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]   # schnelle Modelle zuerst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("modelle", nargs="*", default=REIHENFOLGE)
    parser.add_argument("--prozesse", type=int, default=4)
    parser.add_argument("--kontrollmodell", action="store_true",
                        help="Kontrollmodell: GITTER_KONTROLLMODELL auf der Kontrollmatrix")
    parser.add_argument("--teamrelativ", action="store_true",
                        help="teamrelative Merkmale (teammittel_abziehen), Dateien tuning_teamrel_<modell>.csv")
    parser.add_argument("--nachtrag", action="store_true", help="Nachtrag-Gitter GITTER_NACHTRAG statt GITTER")
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    prozesse = max(1, min(argumente.prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")

    alle_runden = aufbereiten(merkmale_laden())
    fahrer = geeignete_fahrer(alle_runden)
    runden = alle_runden[alle_runden["driver"].isin(fahrer)].reset_index(drop=True)
    tuning_rennen = tuning_rennen_waehlen(runden)        # vor dem Teamabzug wählen: dieselben Rennen wie sonst
    if argumente.teamrelativ:                            # Teammittel über alle Fahrer, wie in stufe_b_rechnen
        runden = teamrelative_merkmale(alle_runden, fahrer)
    merkmale = kontrollmatrix(runden) if argumente.kontrollmodell else merkmalsmatrix(runden)
    fahrer_je_runde = runden["driver"].to_numpy()
    print(f"{len(runden)} Runden, {runden['driver'].nunique()} Fahrer, {len(tuning_rennen)} Tuning-Rennen, "
          f"prozesse={prozesse}", flush=True)
    modellnamen = list(GITTER_KONTROLLMODELL) if argumente.kontrollmodell else argumente.modelle
    for name in modellnamen:
        gitter_je_modell = (GITTER_KONTROLLMODELL if argumente.kontrollmodell
                            else GITTER_NACHTRAG if argumente.nachtrag else GITTER)
        assert name in gitter_je_modell, name
        gitter = gitter_je_modell[name] if (argumente.kontrollmodell or argumente.nachtrag) else None
        praefix = ("tuning_nuisance_" if argumente.kontrollmodell
                   else "tuning_teamrel_" if argumente.teamrelativ else "tuning_")
        endung = "_ext" if argumente.nachtrag else ""
        tabelle = zwischengespeichert(
            ERGEBNISORDNER / f"{praefix}{name}{endung}.csv",
            lambda: einstellungen_bewerten(name, merkmale, fahrer_je_runde, runden, tuning_rennen,
                                           gitter=gitter, prozesse=prozesse),
            neu_rechnen=argumente.neu_rechnen)
        print(f"\n== {name} ==\n{tabelle.head(5).to_string()}", flush=True)


if __name__ == "__main__":
    main()
