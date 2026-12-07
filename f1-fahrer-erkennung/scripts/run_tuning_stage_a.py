"""Tuning für Stufe A auf den Duellen der Tuning-Rennen. Aufruf:
python -m scripts.run_tuning_stage_a same_race_halves|loro [modell ...] [--n-jobs 8]

Schreibt results/tuning_stage_a_<mode>_<modell>.csv (vorhandene bleiben, --recompute erzwingt).
"""
import argparse
import warnings

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmale_laden, aufbereiten
from src.ergebnisse import zwischengespeichert
from src.einstellungen_waehlen import GITTER_STUFE_A_NACHTRAG, GITTER_STUFE_A, tuning_rennen_waehlen, einstellungen_bewerten_stufe_a

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ORDER = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["same_race_halves", "loro"])
    ap.add_argument("models", nargs="*", default=ORDER)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--extend", action="store_true", help="Nachtrag GITTER_STUFE_A_NACHTRAG[mode]")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    df = aufbereiten(merkmale_laden())
    races = tuning_rennen_waehlen(df[df["driver"].isin(geeignete_fahrer(df))])
    print(f"{a.mode}: {len(df)} Runden, {len(races)} Tuning-Rennen, n_jobs={n_jobs}", flush=True)
    names = list(GITTER_STUFE_A_NACHTRAG[a.mode]) if a.extend else a.models
    for name in names:
        assert name in GITTER_STUFE_A, name
        grid = GITTER_STUFE_A_NACHTRAG[a.mode][name] if a.extend else None
        suffix = "_ext" if a.extend else ""
        table = zwischengespeichert(ERGEBNISORDNER / f"tuning_stage_a_{a.mode}_{name}{suffix}.csv",
                       lambda: einstellungen_bewerten_stufe_a(name, df, races, a.mode, gitter=grid, prozesse=n_jobs),
                       neu_rechnen=a.recompute)
        print(f"\n== {name} ==\n{table.head(5).round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
