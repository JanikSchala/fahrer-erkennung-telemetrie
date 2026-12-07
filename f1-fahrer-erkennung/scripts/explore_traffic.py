"""Erweiterung (Notebook 08): Hilft es, Runden im Verkehr aus dem Training zu nehmen?

Stufe B, LORO, L2 und LDA. Training: alle Runden bzw. nur Runden mit mindestens 1 s / 2 s Abstand zum
Vordermann am Rundenstart. Test: immer alle Runden des Testrennens, ausgewertet nach Abstand.
Aufruf auf dem Server: python -m scripts.explore_traffic --n-jobs 9
Ergebnis: results/explore_traffic.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from src.konstanten import DATENORDNER, ERGEBNISORDNER, ZUFALLSSTARTWERT
from src.aufbereitung import geeignete_fahrer, merkmalsmatrix, merkmale_laden, aufbereiten
from src.bewertung import ueber_aufteilungen_bewerten
from src.modelle import modelle_erzeugen
from src.stufe_b import aufteilungen_stufe_b
from src.einstellungen_waehlen import tuning_rennen_waehlen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
THRESHOLDS = {"alle": None, "ab 1 s": 1.0, "ab 2 s": 2.0}
BINS = [0, 1, 2, np.inf]
LABELS = ["unter 1 s", "1 bis 2 s", "ab 2 s"]


def load_gaps() -> pd.DataFrame:
    files = sorted((DATENORDNER / "traffic").glob("202[2-5]_*.parquet"))
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=9)
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    base = aufbereiten(merkmale_laden())
    base = base.merge(load_gaps(), on=["race_id", "driver", "lap_number"], how="left")
    skip = tuning_rennen_waehlen(base[base["driver"].isin(geeignete_fahrer(base))])
    df = base[base["driver"].isin(geeignete_fahrer(base))].reset_index(drop=True)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    gap = df["gap_ahead_s"].to_numpy()
    folds = list(aufteilungen_stufe_b(df, "loro", skip))
    print(f"{len(df)} Runden, {len(folds)} Testrennen, n_jobs={n_jobs}", flush=True)

    models = modelle_erzeugen()
    rows = []
    variants = {}
    rng = np.random.default_rng(ZUFALLSSTARTWERT)
    for variant, thr in THRESHOLDS.items():
        keep = np.ones(len(df), bool) if thr is None else ~(gap < thr)     # NaN-Abstand bleibt drin
        variants[variant] = keep
        if thr is not None:      # Kontrolle: gleich viele Runden zufällig weglassen statt der Verkehrsrunden
            variants[f"zufällig wie {variant}"] = rng.random(len(df)) < keep.mean()
    for variant, keep in variants.items():
        vfolds = [(tr[keep[tr]], te) for tr, te in folds]
        for name in ("logreg_l2", "lda"):
            r = ueber_aufteilungen_bewerten(models[name], X, y, vfolds, prozesse=n_jobs)
            ok = pd.Series(r.wahre_fahrer == r.vorhergesagte_fahrer)
            b = pd.cut(pd.Series(gap[r.testzeilen]), BINS, right=False, labels=LABELS)
            row = {"training": variant, "model": name, "train_share": float(keep.mean()), "alle Testrunden": r.genauigkeit}
            row.update(ok.groupby(b, observed=False).mean().to_dict())
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(ERGEBNISORDNER / "explore_traffic.csv", index=False)


if __name__ == "__main__":
    main()
