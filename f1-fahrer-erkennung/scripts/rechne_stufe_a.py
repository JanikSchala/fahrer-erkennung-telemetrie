"""Stufe A auf dem Server rechnen. Aufruf: python -m scripts.rechne_stufe_a [--prozesse 8]

Schreibt results/stage_a_<modus>.csv für beide Modi (vorhandene Dateien bleiben, --neu-rechnen erzwingt es).
Tuning-Rennen sind nie Testrennen (dieselbe Wahl wie in scripts/rechne_tuning.py). Die Modelle nutzen die
Einstellungen aus results/tuning_stage_a_<modus>_*.csv (scripts/rechne_tuning_stufe_a.py).
Mit --mit-cnn nur das 1D-CNN (Einstellungen aus results/tuning_cnn.csv, wie in Stufe C) nach
results/stage_a_<modus>_cnn.csv, höchstens 3 Prozesse auf einer GPU; die übrigen Dateien bleiben unberührt.
"""
import argparse
import time
import warnings

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden
from src.einstellungen_waehlen import GITTER_STUFE_A, modelle_mit_besten_einstellungen, tuning_rennen_waehlen
from src.cnn import HOECHSTENS_GPU_PROZESSE, cnn_mit_besten_einstellungen
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER
from src.stufe_a import stufe_a_rechnen, stufe_a_zusammenfassen

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)


def stufe_a_laufen(prozesse=8, mit_cnn=False, neu_rechnen=False) -> None:
    """Stufe A in beiden Modi rechnen (klassische Modelle oder nur das CNN) und speichern; Fertiges bleibt."""
    prozesse = max(1, min(prozesse, HOECHSTENS_GPU_PROZESSE if mit_cnn else HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    runden = aufbereiten(merkmale_laden())
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    print(f"{len(runden)} Runden, Tuning-Rennen ausgenommen: {len(tuning_rennen)}, prozesse={prozesse}", flush=True)
    for modus in ("same_race_halves", "loro"):
        if mit_cnn:
            pfad, modelle = ERGEBNISORDNER / f"stage_a_{modus}_cnn.csv", {"cnn": cnn_mit_besten_einstellungen()}
        else:
            fehlend = [name for name in GITTER_STUFE_A
                       if not (ERGEBNISORDNER / f"tuning_stage_a_{modus}_{name}.csv").exists()]
            if fehlend:                                # sonst stille Rückkehr zu den Einstellungen von Stufe B
                raise FileNotFoundError(f"Tuning fehlt für {modus}: {fehlend} (scripts.rechne_tuning_stufe_a)")
            pfad = ERGEBNISORDNER / f"stage_a_{modus}.csv"
            modelle = modelle_mit_besten_einstellungen(f"tuning_stage_a_{modus}_", kennzahl="mean_acc")
        startzeit = time.perf_counter()
        tabelle = zwischengespeichert(
            pfad, lambda: stufe_a_rechnen(runden, modelle, modus, nie_testen=tuning_rennen, prozesse=prozesse),
            neu_rechnen=neu_rechnen)
        print(f"\n== {modus} ({time.perf_counter() - startzeit:.0f} s) ==\n"
              f"{stufe_a_zusammenfassen(tabelle, modus).round(3).to_string()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=8)
    parser.add_argument("--neu-rechnen", action="store_true")
    parser.add_argument("--mit-cnn", action="store_true", help="nur das 1D-CNN, Dateien stage_a_<modus>_cnn.csv")
    argumente = parser.parse_args()
    stufe_a_laufen(prozesse=argumente.prozesse, mit_cnn=argumente.mit_cnn, neu_rechnen=argumente.neu_rechnen)


if __name__ == "__main__":
    main()
