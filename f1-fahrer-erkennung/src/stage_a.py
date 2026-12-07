"""Stufe A: Teamkollegen. Gleiches Auto, gleiche Strecke, gleiches Rennen; nur der Fahrer unterscheidet sich.

Je Duell (zwei Fahrer eines Teams in einem Rennen) ein binäres Problem: Welcher der beiden fuhr die Runde?
Zwei Modi:
- same_race_halves: Training auf der ersten Rennhälfte, Test auf der zweiten (dasselbe Rennen, Obergrenze).
- loro: Training auf den anderen Rennen derselben Saison, in denen die beiden Teamkollegen waren,
  Test auf diesem Rennen. Braucht mindestens 3 solcher Rennen (dieses eingeschlossen).
"""
from itertools import combinations
from typing import Iterable, Literal, NamedTuple

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from src.aufbereitung import merkmalsmatrix

Mode = Literal["same_race_halves", "loro"]
MIN_SHARED_RACES = 3


class Duel(NamedTuple):
    race_id: str
    year: int
    team: str
    driver_a: str
    driver_b: str


def teammate_pairs(df: pd.DataFrame, min_laps: int = 8) -> list[Duel]:
    """Alle Paare von Fahrern derselben Team-ID im selben Rennen mit je mindestens min_laps Runden."""
    counts = df.groupby(["race_id", "year", "team", "driver"]).size()
    counts = counts[counts >= min_laps]
    duels = []
    for (race, year, team), g in counts.groupby(level=["race_id", "year", "team"]):
        drivers = sorted(g.index.get_level_values("driver"))
        duels += [Duel(race, int(year), team, a, b) for a, b in combinations(drivers, 2)]
    return duels


def _split(duel: Duel, races: np.ndarray, drivers: np.ndarray, laps: np.ndarray, mode: Mode,
           shared: dict) -> tuple[np.ndarray, np.ndarray] | str:
    """Positionelle Trainings- und Testzeilen eines Duells, oder ein Grund fürs Überspringen."""
    pair = (drivers == duel.driver_a) | (drivers == duel.driver_b)
    here = pair & (races == duel.race_id)
    if mode == "same_race_halves":
        cut = np.median(laps[here])
        return np.flatnonzero(here & (laps <= cut)), np.flatnonzero(here & (laps > cut))
    others = shared[(duel.year, duel.team, duel.driver_a, duel.driver_b)] - {duel.race_id}
    if len(others) + 1 < MIN_SHARED_RACES:
        return "zu wenige gemeinsame Rennen"
    return np.flatnonzero(pair & np.isin(races, list(others))), np.flatnonzero(here)


def _fit_duel(models: dict[str, BaseEstimator], X_tr, y_tr, X_te, y_te, driver_b: str) -> list[dict]:
    rows = []
    for name, model in models.items():
        try:
            with warnings.catch_warnings():          # Worker-Prozesse erben keine Warnfilter
                warnings.simplefilter("ignore", ConvergenceWarning)
                m = clone(model).fit(X_tr, y_tr)
            proba_b = m.predict_proba(X_te)[:, list(m.classes_).index(driver_b)]
            pred = m.predict(X_te)
        except ValueError as e:                      # z. B. mehr Nachbarn als Trainingsrunden
            rows.append({"model": name, "accuracy": np.nan, "auc": np.nan, "n_test": len(y_te),
                         "status": f"Fehler: {str(e)[:80]}"})
            continue
        auc = roc_auc_score(y_te == driver_b, proba_b) if len(np.unique(y_te)) == 2 else np.nan
        rows.append({"model": name, "accuracy": float(np.mean(pred == y_te)), "auc": auc,
                     "n_test": len(y_te), "status": "ok"})
    return rows


def run_stage_a(df: pd.DataFrame, models: dict[str, BaseEstimator], mode: Mode,
                skip_races: Iterable[str] = (), test_races: Iterable[str] | None = None, min_laps: int = 8,
                n_jobs: int = 1) -> pd.DataFrame:
    """Je Duell und Modell eine Zeile: race_id, year, team, driver_a, driver_b, model, accuracy, auc,
    n_test, status. Duelle, die sich nicht rechnen lassen, stehen mit status != 'ok' und NaN drin.

    skip_races: Rennen, die nie Testrennen sind (z. B. die Tuning-Rennen); im Training von loro dürfen
    sie vorkommen. test_races: wenn gesetzt, nur Duelle dieser Rennen testen (Tuning).
    n_jobs verteilt die Duelle auf Kerne.
    """
    df = df.reset_index(drop=True)
    X = merkmalsmatrix(df)
    races, drivers, laps = (df[c].to_numpy() for c in ("race_id", "driver", "lap_number"))
    all_duels = teammate_pairs(df, min_laps)
    shared: dict = {}
    for d in all_duels:
        shared.setdefault((d.year, d.team, d.driver_a, d.driver_b), set()).add(d.race_id)
    skip = set(skip_races)
    duels = [d for d in all_duels if d.race_id not in skip]
    if test_races is not None:
        keep = set(test_races)
        duels = [d for d in duels if d.race_id in keep]

    jobs, results = [], {}
    for i, d in enumerate(duels):
        split = _split(d, races, drivers, laps, mode, shared)
        if isinstance(split, str):
            results[i] = [{"model": n, "accuracy": np.nan, "auc": np.nan, "n_test": 0, "status": split}
                          for n in models]
            continue
        tr, te = split
        if len(np.unique(drivers[tr])) < 2 or len(te) == 0:
            results[i] = [{"model": n, "accuracy": np.nan, "auc": np.nan, "n_test": len(te),
                           "status": "eine Klasse fehlt"} for n in models]
            continue
        jobs.append((i, delayed(_fit_duel)(models, X[tr], drivers[tr], X[te], drivers[te], d.driver_b)))
    done = Parallel(n_jobs=n_jobs)(job for _, job in jobs)
    results.update({i: rows for (i, _), rows in zip(jobs, done)})

    out = [{**d._asdict(), **row} for i, d in enumerate(duels) for row in results[i]]
    cols = list(Duel._fields) + ["model", "accuracy", "auc", "n_test", "status"]
    return pd.DataFrame(out, columns=cols)


def summarize_stage_a(table: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Je Modell: n_duels, n_skipped, mean_acc, median_acc, share_above_0_6, mean_auc, chance=0.5, mode."""
    ok = table[table["status"] == "ok"]
    if ok.empty:
        return pd.DataFrame()
    s = ok.groupby("model").agg(n_duels=("accuracy", "size"), mean_acc=("accuracy", "mean"),
                                median_acc=("accuracy", "median"),
                                share_above_0_6=("accuracy", lambda a: float(np.mean(a > 0.6))),
                                mean_auc=("auc", "mean"))
    s.insert(1, "n_skipped", table[table["status"] != "ok"].groupby("model").size()
             .reindex(s.index, fill_value=0))
    s["chance"] = 0.5
    s["mode"] = mode
    return s
