"""Stufe C auf dem Server rechnen. Aufruf: python -m scripts.run_stage_c [modell ...] [--n-jobs 12] [--race-folds 5]

Je Modell results/stage_c_<modell>.csv (eine Zeile je Teamwechsel). Fertiges wird nicht neu gerechnet.
Die Testrennen jedes Wechsels liegen in --race-folds Gruppen; je Gruppe fehlen diese Rennen ganz im
Training. Mit --race-folds 0 die frühere Variante (Training mit den übrigen Runden derselben Rennen),
dann results/stage_c_samerace_<modell>.csv. Alle Gruppen aller Wechsel laufen parallel, die Modelle nacheinander.
Mit OMP_NUM_THREADS=2 belegen 12 Prozesse etwa 24 Kerne.
Höchstens 9 Prozesse (15 % des Servers, Vorgabe Janik). Tuning-Rennen sind nie im Test.
Modelle mit den getunten Einstellungen aus Stufe B (modelle_erzeugen).
"""
import argparse
import time
import warnings

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmale_laden, aufbereiten
from src.stufe_c import teamwechsel_finden, stufe_c_rechnen
from src.einstellungen_waehlen import tuning_rennen_waehlen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
MODELS = ["logreg_l2", "lda", "forest", "logreg_l1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--race-folds", type=int, default=5)
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    df = aufbereiten(merkmale_laden())
    skip = tuning_rennen_waehlen(df[df["driver"].isin(geeignete_fahrer(df))])
    print(f"{len(df)} Runden, {len(teamwechsel_finden(df))} Wechsel, Tuning-Rennen {skip}", flush=True)
    for name in a.models:
        path = ERGEBNISORDNER / (f"stage_c_{name}.csv" if a.race_folds else f"stage_c_samerace_{name}.csv")
        if path.exists():
            print(f"  {name}: vorhanden", flush=True)
            continue
        t0 = time.perf_counter()
        out = stufe_c_rechnen(df, name, nie_testen=skip, prozesse=n_jobs, rennen_gruppen=a.race_folds or None)
        out.assign(seconds=time.perf_counter() - t0).to_csv(path, index=False)
        print(f"  {name}: als er selbst {out['share_as_driver'].mean():.3f}, "
              f"als neues Team {out['share_as_new_team_driver'].mean():.3f}, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
