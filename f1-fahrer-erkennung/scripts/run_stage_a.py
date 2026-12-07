"""Stufe A auf dem Server rechnen. Aufruf: python -m scripts.run_stage_a [--n-jobs 16]

Schreibt results/stage_a_<mode>.csv für beide Modi (vorhandene Dateien bleiben, --recompute erzwingt).
Tuning-Rennen sind nie Testrennen (dieselbe Wahl wie in scripts/run_tuning.py). Die Modelle nutzen die
Einstellungen aus results/tuning_stage_a_<mode>_*.csv (scripts/run_tuning_stage_a.py).
"""
import argparse
import time
import warnings

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmale_laden, aufbereiten
from src.ergebnisse import zwischengespeichert
from src.stufe_a import stufe_a_rechnen, stufe_a_zusammenfassen
from src.einstellungen_waehlen import GITTER_STUFE_A, tuning_rennen_waehlen, modelle_mit_besten_einstellungen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    df = aufbereiten(merkmale_laden())
    tuning_races = tuning_rennen_waehlen(df[df["driver"].isin(geeignete_fahrer(df))])
    print(f"{len(df)} Runden, Tuning-Rennen ausgenommen: {len(tuning_races)}, n_jobs={n_jobs}", flush=True)
    for mode in ("same_race_halves", "loro"):
        missing = [n for n in GITTER_STUFE_A if not (ERGEBNISORDNER / f"tuning_stage_a_{mode}_{n}.csv").exists()]
        if missing:                                    # sonst stille Rückkehr zu den Stufe-B-Einstellungen
            raise SystemExit(f"Tuning fehlt für {mode}: {missing} (scripts/run_tuning_stage_a.py)")
        t0 = time.perf_counter()
        table = zwischengespeichert(ERGEBNISORDNER / f"stage_a_{mode}.csv",
                       lambda: stufe_a_rechnen(df, modelle_mit_besten_einstellungen(f"tuning_stage_a_{mode}_", kennzahl="mean_acc"), mode,
                                           nie_testen=tuning_races, prozesse=n_jobs),
                       neu_rechnen=a.recompute)
        print(f"\n== {mode} ({time.perf_counter() - t0:.0f} s) ==\n"
              f"{stufe_a_zusammenfassen(table, mode).round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
