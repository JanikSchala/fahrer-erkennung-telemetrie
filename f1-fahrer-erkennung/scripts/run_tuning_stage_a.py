"""Tuning für Stufe A auf den Duellen der Tuning-Rennen. Aufruf:
python -m scripts.run_tuning_stage_a same_race_halves|loro [modell ...] [--n-jobs 8]

Schreibt results/tuning_stage_a_<mode>_<modell>.csv (vorhandene bleiben, --recompute erzwingt).
"""
import argparse
import warnings

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmale_laden, aufbereiten
from src.results import cached
from src.tuning import STAGE_A_EXTENSIONS, STAGE_A_GRIDS, pick_tuning_races, tune_stage_a

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ORDER = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["same_race_halves", "loro"])
    ap.add_argument("models", nargs="*", default=ORDER)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--extend", action="store_true", help="Nachtrag STAGE_A_EXTENSIONS[mode]")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    df = aufbereiten(merkmale_laden())
    races = pick_tuning_races(df[df["driver"].isin(geeignete_fahrer(df))])
    print(f"{a.mode}: {len(df)} Runden, {len(races)} Tuning-Rennen, n_jobs={n_jobs}", flush=True)
    names = list(STAGE_A_EXTENSIONS[a.mode]) if a.extend else a.models
    for name in names:
        assert name in STAGE_A_GRIDS, name
        grid = STAGE_A_EXTENSIONS[a.mode][name] if a.extend else None
        suffix = "_ext" if a.extend else ""
        table = cached(ERGEBNISORDNER / f"tuning_stage_a_{a.mode}_{name}{suffix}.csv",
                       lambda: tune_stage_a(name, df, races, a.mode, grid=grid, n_jobs=n_jobs),
                       recompute=a.recompute)
        print(f"\n== {name} ==\n{table.head(5).round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
