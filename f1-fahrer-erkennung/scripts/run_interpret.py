"""Rechnungen für Notebook 06 auf dem Server. Aufruf: python -m scripts.run_interpret [abschnitt ...] [--n-jobs 16]

Abschnitte:
  importance  Random Forest (getunte Einstellungen) auf allen geeigneten Fahrern und allen Rennen, drei Ziele:
              Fahrer, Team, Fahrer auf teamrelativen Merkmalen -> results/importance_forest.csv
  lasso       L1-Regression auf allen geeigneten Fahrern -> results/lasso_coef.csv (je Merkmal) und
              results/lasso_coef_by_driver.csv (je Fahrer und Merkmal; Koeffizienten auf standardisierten Merkmalen)
  curve       Lernkurve über 1, 2, 3 Saisons, Test 2025 ohne Tuning-Rennen, LDA und L2 -> results/learning_curve.csv
  projection  LDA-Projektion aller Runden der geeigneten Fahrer -> results/lda_projection.csv
Fertiges wird nicht neu gerechnet. Höchstens 9 Prozesse (15 % des Servers, Vorgabe Janik).
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.konstanten import ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmalsmatrix, merkmale_laden, aufbereiten, teamrelative_merkmale
from src.interpretation import lda_projektion, lernkurve_ueber_saisons, wichtigkeit_je_abschnitt
from src.modelle import modelle_erzeugen
from src.einstellungen_waehlen import tuning_rennen_waehlen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
SECTIONS = ["importance", "lasso", "curve", "projection"]


def importance(df, teamrel, n_jobs):
    forest = modelle_erzeugen(prozesse=n_jobs)["forest"]
    out = None
    for tag, data, target in (("driver", df, "driver"), ("team", df, "team"), ("teamrel", teamrel, "driver")):
        t0 = time.perf_counter()
        m = clone(forest).fit(merkmalsmatrix(data), data[target].to_numpy())
        imp = wichtigkeit_je_abschnitt(m.feature_importances_).rename(columns={"importance": f"importance_{tag}"})
        out = imp if out is None else out.assign(**{f"importance_{tag}": imp[f"importance_{tag}"]})
        print(f"  importance/{tag}: {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def lasso(df):
    m = modelle_erzeugen()["logreg_l1"].fit(merkmalsmatrix(df), df["driver"].to_numpy())
    coef = m[-1].coef_                                  # Klassen x Merkmale, auf standardisierten Merkmalen
    sections = wichtigkeit_je_abschnitt(np.zeros(coef.shape[1]))[["channel", "position"]]
    summary = sections.assign(n_nonzero=(coef != 0).sum(axis=0), mean_abs=np.abs(coef).mean(axis=0))
    by_driver = pd.DataFrame(coef.T, columns=m.classes_)
    return summary, pd.concat([sections, by_driver], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sections", nargs="*", default=SECTIONS)
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")

    base = aufbereiten(merkmale_laden())
    skip = tuning_rennen_waehlen(base[base["driver"].isin(geeignete_fahrer(base))])
    df = base[base["driver"].isin(geeignete_fahrer(base))].reset_index(drop=True)
    print(f"{len(df)} Runden, {df['driver'].nunique()} Fahrer", flush=True)

    for section in a.sections:
        t0 = time.perf_counter()
        if section == "importance" and not (ERGEBNISORDNER / "importance_forest.csv").exists():
            importance(df, teamrelative_merkmale(base, geeignete_fahrer(base)), n_jobs).to_csv(ERGEBNISORDNER / "importance_forest.csv", index=False)
        elif section == "lasso" and not (ERGEBNISORDNER / "lasso_coef.csv").exists():
            summary, by_driver = lasso(df)
            by_driver.to_csv(ERGEBNISORDNER / "lasso_coef_by_driver.csv", index=False)
            summary.to_csv(ERGEBNISORDNER / "lasso_coef.csv", index=False)
        elif section == "curve" and not (ERGEBNISORDNER / "learning_curve.csv").exists():
            pd.concat([lernkurve_ueber_saisons(base, m, nie_testen=skip) for m in ("lda", "logreg_l2")],
                      ignore_index=True).to_csv(ERGEBNISORDNER / "learning_curve.csv", index=False)
        elif section == "projection" and not (ERGEBNISORDNER / "lda_projection.csv").exists():
            Z, ev = lda_projektion(merkmalsmatrix(df), df["driver"].to_numpy())
            df[["race_id", "year", "driver", "team"]].assign(
                z1=Z[:, 0], z2=Z[:, 1], explained_1=ev[0], explained_2=ev[1]).to_csv(
                ERGEBNISORDNER / "lda_projection.csv", index=False)
        else:
            print(f"  {section}: vorhanden oder unbekannt", flush=True)
            continue
        print(f"  {section}: fertig, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
