"""Hyperparameter-Tuning auf den Tuning-Rennen (Stufe-B-Daten). Aufruf: python -m scripts.run_tuning [modell ...]

Schreibt results/tuning_<modell>.csv (vorhandene Dateien werden nicht neu gerechnet, --recompute erzwingt es).
Nutzt höchstens MAX_JOBS Kerne je Lauf (der Server wird geteilt).
"""
import argparse
import warnings

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import (geeignete_fahrer, merkmalsmatrix, merkmale_laden, kontrollmatrix, aufbereiten,
                         teamrelative_merkmale)
from src.ergebnisse import zwischengespeichert
from src.einstellungen_waehlen import GITTER_NACHTRAG, GITTER, GITTER_KONTROLLMODELL, tuning_rennen_waehlen, einstellungen_bewerten

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ORDER = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]   # schnelle zuerst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=ORDER)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--nuisance", action="store_true", help="Kontrollmodell: GITTER_KONTROLLMODELL auf kontrollmatrix")
    ap.add_argument("--team-relative", action="store_true",
                    help="teamrelative Merkmale (teammittel_abziehen), Dateien tuning_teamrel_<modell>.csv")
    ap.add_argument("--extend", action="store_true", help="Nachtrag-Gitter GITTER_NACHTRAG statt GITTER")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    base = aufbereiten(merkmale_laden())
    drivers = geeignete_fahrer(base)
    df = base[base["driver"].isin(drivers)].reset_index(drop=True)
    races = tuning_rennen_waehlen(df)                    # vor dem Teamabzug wählen: dieselben Rennen wie sonst
    if a.team_relative:                              # Teammittel über alle Fahrer, wie in stufe_b_rechnen
        df = teamrelative_merkmale(base, drivers)
    X = kontrollmatrix(df) if a.nuisance else merkmalsmatrix(df)
    y = df["driver"].to_numpy()
    print(f"{len(df)} Runden, {df['driver'].nunique()} Fahrer, {len(races)} Tuning-Rennen, n_jobs={n_jobs}", flush=True)
    names = list(GITTER_KONTROLLMODELL) if a.nuisance else a.models
    for name in names:
        grids = GITTER_KONTROLLMODELL if a.nuisance else GITTER_NACHTRAG if a.extend else GITTER
        assert name in grids, name
        grid = grids[name] if (a.nuisance or a.extend) else None
        prefix = "tuning_nuisance_" if a.nuisance else "tuning_teamrel_" if a.team_relative else "tuning_"
        suffix = "_ext" if a.extend else ""
        table = zwischengespeichert(ERGEBNISORDNER / f"{prefix}{name}{suffix}.csv",
                       lambda: einstellungen_bewerten(name, X, y, df, races, gitter=grid, prozesse=n_jobs), neu_rechnen=a.recompute)
        print(f"\n== {name} ==\n{table.head(5).to_string()}", flush=True)


if __name__ == "__main__":
    main()
