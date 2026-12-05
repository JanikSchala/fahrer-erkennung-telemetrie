"""Stufe C: Teamwechsler. Erkennt das Modell einen Fahrer im neuen Auto wieder?

Trainiert wird auf allen Runden außer denen des Wechslers im neuen Team (seine Runden im alten
Team bleiben drin), getestet genau auf diesen. Landet die Vorhersage beim Wechsler selbst, hat das
Modell den Fahrer gelernt; landet sie bei den Stammfahrern des neuen Teams, hat es das Auto gelernt.
"""
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning

from src.dataset import feature_matrix
from src.models import make_models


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


def _top_preds(pred: np.ndarray, n: int = 3) -> str:
    counts = pd.Series(pred).value_counts(normalize=True).head(n)
    return ", ".join(f"{d} {share:.0%}" for d, share in counts.items())


def _one_switch(df: pd.DataFrame, sw, base: BaseEstimator, model_name: str, min_laps: int, skip: set) -> dict:
    """Ein Wechsel: ohne seine Runden im neuen Team trainieren, auf diesen testen."""
    new_stint = ((df["driver"] == sw.driver) & (df["team"] == sw.new_team)
                 & (df["race_id"] >= sw.first_new_race)).to_numpy()
    test = new_stint & ~df["race_id"].isin(skip).to_numpy()
    train_df = df[~new_stint]
    counts = train_df["driver"].value_counts()
    train_df = train_df[train_df["driver"].isin(counts.index[counts >= min_laps])]
    test_df = df[test]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = clone(base).fit(feature_matrix(train_df), train_df["driver"].to_numpy())
    pred = fitted.predict(feature_matrix(test_df))

    test_races = set(test_df["race_id"])
    new_mates = set(df.loc[(df["team"] == sw.new_team) & df["race_id"].isin(test_races), "driver"]) - {sw.driver}
    old_races = set(df.loc[(df["driver"] == sw.driver) & (df["team"] == sw.old_team), "race_id"])
    old_mates = set(df.loc[(df["team"] == sw.old_team) & df["race_id"].isin(old_races), "driver"]) - {sw.driver}
    old_mates -= new_mates

    as_driver = pred == sw.driver
    as_new = np.isin(pred, list(new_mates))
    as_old = np.isin(pred, list(old_mates))
    n_classes = train_df["driver"].nunique()
    return dict(driver=sw.driver, old_team=sw.old_team, new_team=sw.new_team,
                first_new_race=sw.first_new_race, model=model_name, n_new_laps=int(test.sum()),
                share_as_driver=float(as_driver.mean()), share_as_new_team_driver=float(as_new.mean()),
                share_as_old_team_mate=float(as_old.mean()),
                share_other=float(1 - as_driver.mean() - as_new.mean() - as_old.mean()),
                chance=1 / n_classes, n_classes=n_classes,
                new_team_drivers=" ".join(sorted(new_mates)), old_team_mates=" ".join(sorted(old_mates)),
                top_preds=_top_preds(pred),
                pred_counts=" ".join(f"{d}:{n}" for d, n in pd.Series(pred).value_counts().items()))


def run_stage_c(df: pd.DataFrame, model_name: str = "forest", min_laps: int = 100,
                skip_races: Iterable[str] = (), model: BaseEstimator | None = None,
                n_jobs: int = 1) -> pd.DataFrame:
    """Je Wechsel: Anteile der Testrunden, die als der Fahrer selbst, als Fahrer des neuen Teams,
    als alter Teamkollege oder als jemand anderes vorhergesagt werden (Summe 1).

    Training: alle Runden außer denen des Wechslers im neuen Team; Fahrer mit weniger als
    `min_laps` Trainingsrunden fallen aus dem Training. Rennen aus `skip_races` (Tuning-Rennen)
    sind nie im Test. Die Anteile schließen sich aus: Wer zugleich alter Teamkollege und Fahrer
    des neuen Teams ist, zählt zum neuen Team. `n_jobs` rechnet die Wechsel parallel.
    """
    base = model if model is not None else make_models(n_jobs=1)[model_name]
    switches = list(find_switchers(df, min_laps).itertuples(index=False))
    rows = Parallel(n_jobs=n_jobs)(delayed(_one_switch)(df, sw, base, model_name, min_laps, set(skip_races))
                                   for sw in switches)
    return pd.DataFrame(rows)
