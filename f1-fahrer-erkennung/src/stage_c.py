"""Stufe C: Teamwechsler. Erkennt das Modell einen Fahrer im neuen Auto wieder?

Getestet wird auf den Runden des Wechslers im neuen Team. Trainiert wird ohne diese Runden (seine
Runden im alten Team bleiben drin) und ohne alle Runden der jeweils getesteten Rennen, damit der
neue Teamkollege nicht aus demselben Rennen im Training steckt (Testrennen in Gruppen, wie LORO). Landet die Vorhersage beim Wechsler selbst, hat das
Modell den Fahrer gelernt; landet sie bei den Stammfahrern des neuen Teams, hat es das Auto gelernt.
"""
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning

from src.aufbereitung import merkmalsmatrix
from src.modelle import modelle_erzeugen


def find_switchers(df: pd.DataFrame, min_laps: int = 100) -> pd.DataFrame:
    """Ein Eintrag je Wechsel in ein Team, für das der Fahrer vorher noch nie gefahren ist.

    Die Spalte `team` muss normalisiert sein (Umbenennungen zählen dann nicht). Rückkehr in ein
    früheres Team ist kein Wechsel. Beide Seiten brauchen mindestens `min_laps` Runden.
    """
    rows = []
    per_race = df.groupby(["driver", "race_id"])["team"].first().reset_index().sort_values(["driver", "race_id"])
    for driver, races in per_race.groupby("driver"):
        seen, current = set(), None
        for race, team in zip(races["race_id"], races["team"]):
            if current is not None and team != current and team not in seen:
                mine = df["driver"] == driver
                rows.append(dict(driver=driver, old_team=current, new_team=team, first_new_race=race,
                                 n_laps_old=int((mine & (df["team"] == current)).sum()),
                                 n_laps_new=int((mine & (df["team"] == team) & (df["race_id"] >= race)).sum())))
            seen.add(team)
            current = team
    out = pd.DataFrame(rows, columns=["driver", "old_team", "new_team", "first_new_race", "n_laps_old", "n_laps_new"])
    out = out[(out["n_laps_old"] >= min_laps) & (out["n_laps_new"] >= min_laps)]
    return out.sort_values("first_new_race", kind="stable").reset_index(drop=True)


def moved_team(laps: pd.DataFrame, history: pd.DataFrame, year: int) -> np.ndarray:
    """Je Runde aus `laps`: fährt der Fahrer in einem anderen Team als in seinem letzten Rennen vor `year`?

    `history` liefert das letzte Team je Fahrer (Spalten driver, team, race_id, year). Fahrer ohne
    Rennen vor `year` gelten nicht als gewechselt. Ein Fahrer, der nur kurz woanders fährt und
    zurückkehrt, zählt nur in diesen Rennen.
    """
    before = history[history["year"] < year].sort_values("race_id")
    last_team = before.groupby("driver")["team"].last()
    prev = laps["driver"].map(last_team)
    return (prev.notna() & (laps["team"] != prev)).to_numpy()


def _top_preds(pred: np.ndarray, n: int = 3) -> str:
    counts = pd.Series(pred).value_counts(normalize=True).head(n)
    return ", ".join(f"{d} {share:.0%}" for d, share in counts.items())


def _switch_folds(df: pd.DataFrame, sw, skip: set, n_folds: int | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Trainings- und Testmasken für einen Wechsel.

    Test: die Runden des Wechslers im neuen Team (ohne Tuning-Rennen). Mit `n_folds` werden die
    Testrennen reihum auf n_folds Gruppen verteilt; je Gruppe fehlen im Training alle Runden dieser
    Rennen (auch die des neuen Teamkollegen am selben Tag), wie beim Leave-one-race-out.
    Mit `n_folds=None` eine Gruppe, Training sind alle übrigen Runden (frühere Variante).
    Die Runden des Wechslers im neuen Team sind nie im Training.
    """
    stint = ((df["driver"] == sw.driver) & (df["team"] == sw.new_team) & (df["race_id"] >= sw.first_new_race)).to_numpy()
    races = df["race_id"].to_numpy()
    test = stint & ~np.isin(races, list(skip))
    if n_folds is None:
        return [(~stint, test)]
    test_races = sorted(set(races[test]))
    folds = []
    for k in range(min(n_folds, len(test_races))):
        held = np.isin(races, test_races[k::n_folds])
        folds.append((~stint & ~held, test & held))
    return folds


def _fit_predict(df: pd.DataFrame, train: np.ndarray, test: np.ndarray, base: BaseEstimator,
                 min_laps: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Trainieren (nur Fahrer mit mindestens min_laps Trainingsrunden) und die Testrunden vorhersagen."""
    train_df = df[train]
    counts = train_df["driver"].value_counts()
    train_df = train_df[train_df["driver"].isin(counts.index[counts >= min_laps])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = clone(base).fit(merkmalsmatrix(train_df), train_df["driver"].to_numpy())
    return np.flatnonzero(test), fitted.predict(merkmalsmatrix(df[test])), train_df["driver"].nunique()


def _summarize(df: pd.DataFrame, sw, model_name: str, idx: np.ndarray, pred: np.ndarray, chance: float,
               n_classes: int, n_folds: int | None) -> dict:
    """Anteile für einen Wechsel aus allen Vorhersagen seiner Testrunden."""
    test_df = df.iloc[idx]
    test_races = set(test_df["race_id"])
    new_mates = set(df.loc[(df["team"] == sw.new_team) & df["race_id"].isin(test_races), "driver"]) - {sw.driver}
    old_races = set(df.loc[(df["driver"] == sw.driver) & (df["team"] == sw.old_team), "race_id"])
    old_mates = set(df.loc[(df["team"] == sw.old_team) & df["race_id"].isin(old_races), "driver"]) - {sw.driver}
    old_mates -= new_mates

    as_driver = pred == sw.driver
    as_new = np.isin(pred, list(new_mates))
    as_old = np.isin(pred, list(old_mates))
    return dict(driver=sw.driver, old_team=sw.old_team, new_team=sw.new_team,
                first_new_race=sw.first_new_race, model=model_name, n_new_laps=len(idx),
                share_as_driver=float(as_driver.mean()), share_as_new_team_driver=float(as_new.mean()),
                share_as_old_team_mate=float(as_old.mean()),
                share_other=float(1 - as_driver.mean() - as_new.mean() - as_old.mean()),
                chance=chance, n_classes=n_classes, race_folds=n_folds if n_folds is not None else 0,
                new_team_drivers=" ".join(sorted(new_mates)), old_team_mates=" ".join(sorted(old_mates)),
                top_preds=_top_preds(pred),
                pred_counts=" ".join(f"{d}:{n}" for d, n in pd.Series(pred).value_counts().items()))


def run_stage_c(df: pd.DataFrame, model_name: str = "forest", min_laps: int = 100,
                skip_races: Iterable[str] = (), model: BaseEstimator | None = None,
                n_jobs: int = 1, race_folds: int | None = 5) -> pd.DataFrame:
    """Je Wechsel: Anteile der Testrunden, die als der Fahrer selbst, als Fahrer des neuen Teams,
    als alter Teamkollege oder als jemand anderes vorhergesagt werden (Summe 1).

    Training: ohne die Runden des Wechslers im neuen Team und (mit `race_folds`) ohne alle Runden
    der jeweils getesteten Rennen, siehe `_switch_folds`. Fahrer mit weniger als `min_laps`
    Trainingsrunden fallen aus dem Training. Rennen aus `skip_races` (Tuning-Rennen) sind nie im
    Test. Die Anteile schließen sich aus: Wer zugleich alter Teamkollege und Fahrer des neuen Teams
    ist, zählt zum neuen Team. `chance` und `n_classes` sind über die Gruppen nach Testrunden
    gemittelt. `n_jobs` rechnet alle Gruppen aller Wechsel parallel.
    """
    base = model if model is not None else modelle_erzeugen(prozesse=1)[model_name]
    switches = list(find_switchers(df, min_laps).itertuples(index=False))
    tasks = [(i, train, test) for i, sw in enumerate(switches)
             for train, test in _switch_folds(df, sw, set(skip_races), race_folds)]
    outs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(df, train, test, base, min_laps) for _, train, test in tasks)
    rows = []
    for i, sw in enumerate(switches):
        parts = [o for (j, _, _), o in zip(tasks, outs) if j == i]
        idx = np.concatenate([p[0] for p in parts])
        pred = np.concatenate([p[1] for p in parts])
        order = np.argsort(idx)
        sizes = np.array([len(p[0]) for p in parts])
        classes = np.array([p[2] for p in parts])
        rows.append(_summarize(df, sw, model_name, idx[order], pred[order], float(np.average(1 / classes, weights=sizes)),
                               int(round(np.average(classes, weights=sizes))), race_folds))
    return pd.DataFrame(rows)
