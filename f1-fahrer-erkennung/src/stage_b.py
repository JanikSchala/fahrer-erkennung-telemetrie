"""Stufe B: alle Fahrer. Welcher von N Fahrern ist diese Runde gefahren?

Getestet wird nur auf Rennen, die keine Tuning-Rennen sind (skip_races); im Training dürfen sie vorkommen.
Neben der Fahrer-Genauigkeit zählt die Team-Genauigkeit: Stimmt wenigstens das Team des vorhergesagten
Fahrers (in diesem Rennen)? Der Abstand zwischen beiden zeigt, wie viel das Modell nur am Auto erkennt.
"""
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupKFold

from src.konstanten import MINDESTRUNDEN_JE_FAHRER
from src.aufbereitung import geeignete_fahrer, merkmalsmatrix, kontrollmatrix
from src.bewertung import zufallsniveau, ueber_aufteilungen_bewerten
from src.aufteilung import pruefe_keine_ueberschneidung

Split = Literal["loro", "group10", "season"]
Use = Literal["telemetry", "nuisance"]
TEST_YEAR = 2025


@dataclass
class StageBResult:
    model: str
    split: str
    use: str
    accuracy: float
    top3: float
    team_accuracy: float
    balanced_accuracy: float      # Mittel der Erkennungsrate je Fahrer (jeder Fahrer zählt gleich)
    within_team_accuracy: float   # nur zwischen den Fahrern des eigenen Teams in diesem Rennen gewählt
    chance: float
    n_classes: int
    n_skipped: int
    confusion: pd.DataFrame       # Zeilen wahrer Fahrer, Spalten vorhergesagter Fahrer (Anzahl Runden)
    predictions: pd.DataFrame     # je gewertete Testrunde: race_id, year, team, driver, pred, in_top3, pred_in_team


def stage_b_splits(df: pd.DataFrame, split: Split, skip_races: Iterable[str] = ()
                   ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Folds über positionelle Indizes; Rennen aus skip_races sind nie im Test."""
    races = df["race_id"].to_numpy()
    skip = set(skip_races)
    testable = np.array(sorted(set(races) - skip))
    if split == "loro":
        folds = ((np.flatnonzero(races != r), np.flatnonzero(races == r)) for r in testable)
    elif split == "group10":
        idx = np.flatnonzero(np.isin(races, testable))
        gkf = GroupKFold(n_splits=min(10, len(testable)))
        folds = ((np.setdiff1d(np.arange(len(df)), idx[te]), idx[te])
                 for _, te in gkf.split(idx, groups=races[idx]))
    elif split == "season":
        years = df["year"].to_numpy()
        folds = iter([(np.flatnonzero(years < TEST_YEAR),
                       np.flatnonzero((years == TEST_YEAR) & np.isin(races, testable)))])
    else:
        raise ValueError(split)
    for train, test in folds:
        pruefe_keine_ueberschneidung(df, train, test)
        yield train, test


def _within_team(p: pd.DataFrame) -> float:
    """Anteil richtig, wenn nur zwischen den Fahrern des eigenen Teams im Rennen gewählt wird; nur Teams
    mit mindestens zwei Fahrern im Rennen (mit einem ist die Wahl trivial)."""
    two = p.groupby(["race_id", "team"])["driver"].transform("nunique") >= 2
    return float((p.loc[two, "pred_in_team"] == p.loc[two, "driver"]).mean())


def run_stage_b(df: pd.DataFrame, models: dict[str, BaseEstimator], split: Split, use: Use = "telemetry",
                min_laps: int = MINDESTRUNDEN_JE_FAHRER, channels: tuple[str, ...] | None = None,
                skip_races: Iterable[str] = (), n_jobs: int = 1) -> dict[str, StageBResult]:
    """Alle Modelle auf den geeignete_fahrer bewerten. use="nuisance" nutzt nur die Kontrollmerkmale."""
    df = df[df["driver"].isin(geeignete_fahrer(df, min_laps))].reset_index(drop=True)
    X = merkmalsmatrix(df, channels) if use == "telemetry" else kontrollmatrix(df)
    y = df["driver"].to_numpy()
    folds = list(stage_b_splits(df, split, skip_races))
    team_in_race = df.groupby(["race_id", "driver"])["team"].first().to_dict()
    usual_team = df.groupby("driver")["team"].agg(lambda t: t.mode().iloc[0]).to_dict()
    teammates = df.groupby(["race_id", "team"])["driver"].agg(lambda d: sorted(set(d))).to_dict()

    out = {}
    for name, model in models.items():
        r = ueber_aufteilungen_bewerten(model, X, y, folds, prozesse=n_jobs)
        rows = df.iloc[r.testzeilen]
        pred_team = [team_in_race.get((race, p), usual_team[p]) for race, p in zip(rows["race_id"], r.vorhergesagte_fahrer)]
        top3 = r.klassen[np.argsort(-r.wahrscheinlichkeiten, axis=1)[:, :3]]
        col = {c: i for i, c in enumerate(r.klassen)}
        in_team = [max(teammates[(race, t)], key=lambda d: p[col[d]])
                   for race, t, p in zip(rows["race_id"], rows["team"], r.wahrscheinlichkeiten)]
        predictions = pd.DataFrame({"race_id": rows["race_id"].to_numpy(), "year": rows["year"].to_numpy(),
                                    "team": rows["team"].to_numpy(), "driver": r.wahre_fahrer, "pred": r.vorhergesagte_fahrer,
                                    "in_top3": [t in row for t, row in zip(r.wahre_fahrer, top3)],
                                    "pred_in_team": in_team})
        train_classes = np.unique(np.concatenate([y[tr] for tr, _ in folds]))
        out[name] = StageBResult(
            model=name, split=split, use=use, accuracy=r.genauigkeit, top3=r.top3,
            team_accuracy=float(np.mean(rows["team"].to_numpy() == np.array(pred_team))),
            balanced_accuracy=float(pd.Series(r.wahre_fahrer == r.vorhergesagte_fahrer).groupby(r.wahre_fahrer).mean().mean()),
            within_team_accuracy=_within_team(predictions),
            chance=zufallsniveau(r.wahre_fahrer), n_classes=len(train_classes), n_skipped=r.uebersprungen,
            confusion=pd.crosstab(pd.Series(r.wahre_fahrer, name="driver"), pd.Series(r.vorhergesagte_fahrer, name="pred")),
            predictions=predictions)
    return out


def results_table(results: dict[str, StageBResult]) -> pd.DataFrame:
    """Eine Zeile je Ergebnis, ohne Konfusionsmatrix und Vorhersagen."""
    keep = ["model", "split", "use", "accuracy", "balanced_accuracy", "top3", "team_accuracy", "within_team_accuracy", "chance",
            "n_classes", "n_skipped"]
    return pd.DataFrame([{k: getattr(r, k) for k in keep} for r in results.values()])
