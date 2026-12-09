"""MiniRocket als Vergleich zum 1D-CNN (nur CPU). Aufruf: python -m scripts.rechne_minirocket [--prozesse 6] [--neu-rechnen]

Erst das Tuning von alpha (Ridge-Strafe) auf den 12 Tuning-Rennen (results/tuning_minirocket.csv, beste zuerst),
dann Stufe B mit dem besten alpha: Leave-one-race-out und Saisontest 2025 (results/stage_b_{loro,season}_minirocket.csv
und die Vorhersagen dazu). Fertiges wird übersprungen. Höchstens 6 Prozesse zu je 2 Threads (Vorgabe: 15 % des Servers).
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.einstellungen_waehlen import einstellungen_des_gitters, tuning_rennen_waehlen
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER, probelauf
from src.minirocket import MiniRocketKlassifikator
from scripts.rechne_stufe_b import stufe_b_speichern

HOECHSTENS_PROZESSE = 6
GITTER_MINIROCKET = {"alpha": [10.0, 100.0, 1000.0, 10000.0]}


def _einstellung_bewerten(einstellung, merkmale, fahrer, training, test) -> dict:
    startzeit = time.perf_counter()
    modell = MiniRocketKlassifikator(**einstellung).fit(merkmale[training], fahrer[training])
    genauigkeit = float(np.mean(modell.predict(merkmale[test]) == fahrer[test]))
    print(f"  {einstellung}: {genauigkeit:.3f}", flush=True)
    return {**einstellung, "accuracy": genauigkeit, "seconds": time.perf_counter() - startzeit}


def tuning_rechnen(runden: pd.DataFrame, tuning_rennen: list[str], prozesse: int) -> pd.DataFrame:
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    ist_tuning = runden["race_id"].isin(tuning_rennen).to_numpy()
    training, test = np.flatnonzero(~ist_tuning), np.flatnonzero(ist_tuning)
    einstellungen = list(einstellungen_des_gitters(GITTER_MINIROCKET))
    if probelauf():
        einstellungen = einstellungen[:1]
    zeilen = Parallel(n_jobs=prozesse)(delayed(_einstellung_bewerten)(einstellung, merkmale, fahrer, training, test)
                                       for einstellung in einstellungen)
    return pd.DataFrame(zeilen).sort_values("accuracy", ascending=False, kind="stable").reset_index(drop=True)


def minirocket_laufen(prozesse=HOECHSTENS_PROZESSE, neu_rechnen=False) -> None:
    """Tuning und Stufe B (LORO, Saisontest) für MiniRocket rechnen; Fertiges bleibt, außer neu_rechnen."""
    prozesse = max(1, min(prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    geeignet = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    tuning_rennen = tuning_rennen_waehlen(geeignet)
    tabelle = zwischengespeichert(ERGEBNISORDNER / "tuning_minirocket.csv",
                                  lambda: tuning_rechnen(geeignet, tuning_rennen, prozesse), neu_rechnen=neu_rechnen)
    beste = tabelle.sort_values("accuracy", ascending=False, kind="stable").iloc[0]
    modell = {"minirocket": MiniRocketKlassifikator(alpha=float(beste["alpha"]))}
    for kennung in ("loro", "season"):
        stufe_b_speichern(kennung, alle_runden, modell, kennung, tuning_rennen, prozesse, vorhersagen_speichern=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=HOECHSTENS_PROZESSE)
    parser.add_argument("--neu-rechnen", action="store_true")
    argumente = parser.parse_args()
    minirocket_laufen(prozesse=argumente.prozesse, neu_rechnen=argumente.neu_rechnen)


if __name__ == "__main__":
    main()
