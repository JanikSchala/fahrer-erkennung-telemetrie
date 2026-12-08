"""Tuning des 1D-CNN auf dem Server (GPU). Aufruf: python -m scripts.rechne_tuning_cnn [--prozesse 3] [--neu-rechnen]

Training auf allen Runden der geeigneten Fahrer außer den Tuning-Rennen, Bewertung auf den Runden der 12
Tuning-Rennen (dieselben wie in scripts/rechne_tuning.py). Ein Netz je Einstellung; die Einstellungen laufen
in bis zu 3 Prozessen auf derselben GPU. Schreibt results/tuning_cnn.csv (beste zuerst), die
src.cnn.cnn_mit_besten_einstellungen für alle Stufen liest.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.cnn import HOECHSTENS_GPU_PROZESSE, CnnKlassifikator
from src.einstellungen_waehlen import einstellungen_des_gitters, tuning_rennen_waehlen
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER

GITTER_CNN = {"breite": [1, 2], "epochen": [30, 60], "verschiebung": [3, 10]}   # aus dem Probelauf


def _einstellung_bewerten(einstellung, merkmale, fahrer, training, test) -> dict:
    startzeit = time.perf_counter()
    modell = CnnKlassifikator(**einstellung).fit(merkmale[training], fahrer[training])
    genauigkeit = float(np.mean(modell.predict(merkmale[test]) == fahrer[test]))
    print(f"  {einstellung}: {genauigkeit:.3f}", flush=True)
    return {**einstellung, "accuracy": genauigkeit, "seconds": time.perf_counter() - startzeit}


def tuning_rechnen(runden: pd.DataFrame, tuning_rennen: list[str], prozesse: int) -> pd.DataFrame:
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    ist_tuning = runden["race_id"].isin(tuning_rennen).to_numpy()
    training, test = np.flatnonzero(~ist_tuning), np.flatnonzero(ist_tuning)
    zeilen = Parallel(n_jobs=prozesse)(delayed(_einstellung_bewerten)(einstellung, merkmale, fahrer, training, test)
                                       for einstellung in einstellungen_des_gitters(GITTER_CNN))
    return pd.DataFrame(zeilen).sort_values("accuracy", ascending=False, kind="stable").reset_index(drop=True)


def tuning_cnn_laufen(prozesse=HOECHSTENS_GPU_PROZESSE, neu_rechnen=False) -> None:
    """Tuning des CNN rechnen und nach tuning_cnn.csv schreiben (vorhanden: nur lesen, außer neu_rechnen)."""
    prozesse = max(1, min(prozesse, HOECHSTENS_GPU_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    runden = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    tuning_rennen = tuning_rennen_waehlen(runden)
    print(f"{len(runden)} Runden, {runden['driver'].nunique()} Fahrer, Tuning-Rennen {tuning_rennen}, "
          f"prozesse={prozesse}", flush=True)
    tabelle = zwischengespeichert(ERGEBNISORDNER / "tuning_cnn.csv",
                                  lambda: tuning_rechnen(runden, tuning_rennen, prozesse), neu_rechnen=neu_rechnen)
    print(f"\n== cnn ==\n{tabelle.to_string()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=HOECHSTENS_GPU_PROZESSE)
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    tuning_cnn_laufen(prozesse=argumente.prozesse, neu_rechnen=argumente.neu_rechnen)


if __name__ == "__main__":
    main()
