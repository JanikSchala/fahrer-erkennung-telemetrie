"""Erweiterung (Notebook 08): Tests mit den Daten 2018 bis 2021 und dem Qualifying.

Teile (Aufruf: python -m scripts.explore_extension <teil> ... [--n-jobs 9]):
  era_b   Stufe B (LORO) nur auf 2018 bis 2021
  era_c   Stufe C nur auf 2018 bis 2021 (Wechsel innerhalb der Ära)
  cross   Training Saison Y, Test Saison Y+1 für 2018 bis 2025 (Bruch im Reglement 2021 -> 2022)
  quali   Training auf Rennrunden 2022 bis 2025, Test auf Qualifying-Runden derselben Wochenenden
Ergebnisse: results/explore_ext_<teil>.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.konstanten import DATENORDNER, ERGEBNISORDNER
from src.aufbereitung import geeignete_fahrer, merkmalsmatrix, merkmale_laden, aufbereiten
from src.bewertung import ueber_aufteilungen_bewerten
from src.modelle import modelle_erzeugen
from src.stufe_b import ergebnistabelle, stufe_b_rechnen
from src.stufe_c import hat_team_gewechselt, stufe_c_rechnen, teamwechsel_finden
from src.einstellungen_waehlen import tuning_rennen_waehlen

MAX_JOBS = 9                   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ERA_DIR = DATENORDNER / "features_2018_2021"
QUALI_DIR = DATENORDNER / "features_quali"
LINEAR = ("logreg_l2", "lda")


def era_b(n_jobs):
    e = aufbereiten(merkmale_laden(ERA_DIR))
    skip = tuning_rennen_waehlen(e[e["driver"].isin(geeignete_fahrer(e))])
    print(f"{len(e)} Runden, {len(geeignete_fahrer(e))} Fahrer", flush=True)
    models = modelle_erzeugen()
    res = stufe_b_rechnen(e, {n: models[n] for n in LINEAR}, "loro", nie_testen=skip, prozesse=n_jobs)
    return ergebnistabelle(res)


def era_c(n_jobs):
    e = aufbereiten(merkmale_laden(ERA_DIR))
    skip = tuning_rennen_waehlen(e[e["driver"].isin(geeignete_fahrer(e))])
    print(teamwechsel_finden(e).to_string(), flush=True)
    outs = [stufe_c_rechnen(e, n, nie_testen=skip, prozesse=n_jobs, rennen_gruppen=5).assign(model=n) for n in LINEAR + ("logreg_l1",)]
    return pd.concat(outs, ignore_index=True)


def cross(n_jobs):
    df = pd.concat([aufbereiten(merkmale_laden(ERA_DIR)), aufbereiten(merkmale_laden())], ignore_index=True)
    X, y, years = merkmalsmatrix(df), df["driver"].to_numpy(), df["year"].to_numpy()
    models = modelle_erzeugen()
    rows = []
    for year in range(2018, 2025):
        tr_mask = years == year
        counts = pd.Series(y[tr_mask]).value_counts()
        drivers = counts[counts >= 100].index
        train = np.flatnonzero(tr_mask & np.isin(y, drivers))
        test = np.flatnonzero((years == year + 1) & np.isin(y, drivers))
        moved = hat_team_gewechselt(df.iloc[test], df.iloc[train], year + 1)
        for name in LINEAR:
            r = ueber_aufteilungen_bewerten(models[name], X, y, [(train, test)], prozesse=1)
            ok = r.wahre_fahrer == r.vorhergesagte_fahrer
            mv = moved[np.searchsorted(test, r.testzeilen)]
            rows.append(dict(train=year, test=year + 1, model=name, n_drivers=len(drivers), accuracy=r.genauigkeit,
                             same_team=ok[~mv].mean(), moved_team=ok[mv].mean() if mv.any() else np.nan,
                             n_moved_laps=int(mv.sum()), n_moved_drivers=int(len(set(r.wahre_fahrer[mv]))),
                             chance=1 / len(drivers)))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def quali(n_jobs):
    race = aufbereiten(merkmale_laden())
    race = race[race["driver"].isin(geeignete_fahrer(race))].reset_index(drop=True)
    q = aufbereiten(merkmale_laden(QUALI_DIR), kraftstoff_trend=False)      # Qualifying: kein Kraftstoff-Trend
    q = q[q["driver"].isin(set(race["driver"]))].reset_index(drop=True)
    df = pd.concat([race.assign(session="R"), q.assign(session="Q")], ignore_index=True)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    rid, is_q = df["race_id"].to_numpy(), (df["session"] == "Q").to_numpy()
    races = np.unique(rid[~is_q])
    folds_r, folds_q = [], []
    for _, te in GroupKFold(n_splits=10).split(races, groups=races):
        held = np.isin(rid, races[te])
        train = np.flatnonzero(~is_q & ~held)
        folds_r.append((train, np.flatnonzero(~is_q & held)))
        folds_q.append((train, np.flatnonzero(is_q & held)))
    print(f"{(~is_q).sum()} Rennrunden, {is_q.sum()} Qualifying-Runden, {len(set(y))} Fahrer", flush=True)
    models = modelle_erzeugen()
    team = df["team"].to_numpy()
    usual = df.groupby("driver")["team"].agg(lambda t: t.mode().iloc[0]).to_dict()
    rows = []
    for name in LINEAR:
        for label, folds in (("Rennen", folds_r), ("Qualifying", folds_q)):
            r = ueber_aufteilungen_bewerten(models[name], X, y, folds, prozesse=n_jobs)
            team_acc = np.mean(team[r.testzeilen] == np.array([usual[p] for p in r.vorhergesagte_fahrer]))
            rows.append(dict(model=name, test=label, n_laps=len(r.wahre_fahrer), accuracy=r.genauigkeit, top3=r.top3,
                             team_accuracy_approx=team_acc))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


PARTS = {"era_b": era_b, "era_c": era_c, "cross": cross, "quali": quali}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=list(PARTS))
    ap.add_argument("--n-jobs", type=int, default=9)
    a = ap.parse_args()
    n_jobs = max(1, min(a.n_jobs, MAX_JOBS))
    warnings.filterwarnings("ignore")
    for part in a.parts:
        print(f"\n== {part} ==", flush=True)
        PARTS[part](n_jobs).to_csv(ERGEBNISORDNER / f"explore_ext_{part}.csv", index=False)


if __name__ == "__main__":
    main()
