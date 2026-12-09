"""Bidirektionales LSTM als Vergleich zum 1D-CNN (GPU). Aufruf: python -m scripts.rechne_lstm [--prozesse 3] [--neu-rechnen]

Erst das Tuning auf den 12 Tuning-Rennen (wie beim CNN, results/tuning_lstm.csv, beste zuerst), dann Stufe B mit der
besten Einstellung: Leave-one-race-out und Saisontest 2025 (results/stage_b_{loro,season}_lstm.csv und die
Vorhersagen dazu). Fertiges wird übersprungen. Höchstens 3 Prozesse auf einer GPU.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.cnn import HOECHSTENS_GPU_PROZESSE
from src.einstellungen_waehlen import einstellungen_des_gitters, tuning_rennen_waehlen
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER, probelauf
from src.lstm import LstmKlassifikator
from scripts.rechne_stufe_b import stufe_b_speichern

GITTER_LSTM = {"versteckt": [32, 64, 128], "epochen": [30, 60], "verschiebung": [10]}


def _einstellung_bewerten(einstellung, merkmale, fahrer, training, test) -> dict:
    startzeit = time.perf_counter()
    modell = LstmKlassifikator(**einstellung).fit(merkmale[training], fahrer[training])
    genauigkeit = float(np.mean(modell.predict(merkmale[test]) == fahrer[test]))
    print(f"  {einstellung}: {genauigkeit:.3f}", flush=True)
    return {**einstellung, "accuracy": genauigkeit, "seconds": time.perf_counter() - startzeit}


def tuning_rechnen(runden: pd.DataFrame, tuning_rennen: list[str], prozesse: int) -> pd.DataFrame:
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    ist_tuning = runden["race_id"].isin(tuning_rennen).to_numpy()
    training, test = np.flatnonzero(~ist_tuning), np.flatnonzero(ist_tuning)
    einstellungen = list(einstellungen_des_gitters(GITTER_LSTM))
    if probelauf():
        einstellungen = einstellungen[:1]
    zeilen = Parallel(n_jobs=prozesse)(delayed(_einstellung_bewerten)(einstellung, merkmale, fahrer, training, test)
                                       for einstellung in einstellungen)
    return pd.DataFrame(zeilen).sort_values("accuracy", ascending=False, kind="stable").reset_index(drop=True)


def lstm_laufen(prozesse=HOECHSTENS_GPU_PROZESSE, neu_rechnen=False) -> None:
    """Tuning und Stufe B (LORO, Saisontest) für das LSTM rechnen; Fertiges bleibt, außer neu_rechnen."""
    prozesse = max(1, min(prozesse, HOECHSTENS_GPU_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    geeignet = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    tuning_rennen = tuning_rennen_waehlen(geeignet)
    tabelle = zwischengespeichert(ERGEBNISORDNER / "tuning_lstm.csv",
                                  lambda: tuning_rechnen(geeignet, tuning_rennen, prozesse), neu_rechnen=neu_rechnen)
    beste = tabelle.sort_values("accuracy", ascending=False, kind="stable").iloc[0]
    modell = {"lstm": LstmKlassifikator(**{name: int(beste[name]) for name in GITTER_LSTM})}
    for kennung in ("loro", "season"):
        stufe_b_speichern(kennung, alle_runden, modell, kennung, tuning_rennen, prozesse, vorhersagen_speichern=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=HOECHSTENS_GPU_PROZESSE)
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    lstm_laufen(prozesse=argumente.prozesse, neu_rechnen=argumente.neu_rechnen)


if __name__ == "__main__":
    main()
