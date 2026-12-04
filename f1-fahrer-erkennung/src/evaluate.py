"""Bewertung über Splits nach Rennen: Genauigkeit, Top-k, Team-Genauigkeit, Zufallsniveau."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone


def chance_level(y_test: np.ndarray) -> float:
    """Zufallsniveau: 1 geteilt durch die Zahl der Klassen, die im Test vorkommen."""
    return 1.0 / len(np.unique(y_test))


def majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> float:
    """Genauigkeit, wenn man immer die im Training häufigste Klasse rät."""
    values, counts = np.unique(y_train, return_counts=True)
    return float(np.mean(np.asarray(y_test) == values[np.argmax(counts)]))


def top_k_accuracy(proba: np.ndarray, classes: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Anteil der Runden, deren wahre Klasse unter den k wahrscheinlichsten ist."""
    top = np.asarray(classes)[np.argsort(-proba, axis=1)[:, :k]]
    return float(np.mean([t in row for t, row in zip(y_true, top)]))


def team_accuracy(y_true: np.ndarray, y_pred: np.ndarray, team_of: dict[str, str]) -> float:
    """Anteil der Runden, bei denen wenigstens das Team des vorhergesagten Fahrers stimmt."""
    t = np.array([team_of.get(v) for v in y_true])
    p = np.array([team_of.get(v) for v in y_pred])
    return float(np.mean(t == p))


@dataclass
class EvalResult:
    y_true: np.ndarray
    y_pred: np.ndarray
    proba: np.ndarray            # Spalten in der Reihenfolge von classes
    classes: np.ndarray
    test_index: np.ndarray       # Zeilen (positionell), aufsteigend
    n_skipped: int               # Testrunden, deren Fahrer im Training fehlte
    accuracy: float
    top3: float


def _fit_fold(model, X, y, train, test, classes):
    """Ein Fold: anpassen, Testrunden bekannter Fahrer vorhersagen. Gibt (test, pred, proba, skipped)."""
    col = {c: i for i, c in enumerate(classes)}
    m = clone(model).fit(X[train], y[train])
    seen = np.isin(y[test], m.classes_)
    skipped = int((~seen).sum())
    test = test[seen]
    if len(test) == 0:
        return None, None, None, skipped
    cols = [col[c] for c in m.classes_]
    p = np.zeros((len(test), len(classes)))
    p[:, cols] = m.predict_proba(X[test])
    return test, m.classes_[np.argmax(p[:, cols], axis=1)], p, skipped


def evaluate_splits(model: BaseEstimator, X: np.ndarray, y: np.ndarray,
                    splits: Iterable[tuple[np.ndarray, np.ndarray]], n_jobs: int = 1) -> EvalResult:
    """Modell je Fold neu anpassen und alle Testrunden sammeln.

    Testrunden eines Fahrers, der im Training dieses Folds nicht vorkommt, kann kein Modell richtig
    vorhersagen; sie werden nicht gewertet, nur gezählt (n_skipped).
    n_jobs > 1 rechnet die Folds parallel (joblib); das Ergebnis ist dasselbe wie mit n_jobs=1.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    folds = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(model, X, y, tr, te, classes) for tr, te in splits)
    skipped = sum(f[3] for f in folds)
    folds = [f for f in folds if f[0] is not None]
    idx_all = np.concatenate([f[0] for f in folds])
    order = np.argsort(idx_all)
    test_index = idx_all[order]
    y_pred = np.concatenate([f[1] for f in folds])[order]
    proba = np.vstack([f[2] for f in folds])[order]
    y_true = y[test_index]
    return EvalResult(y_true=y_true, y_pred=y_pred, proba=proba, classes=classes, test_index=test_index,
                      n_skipped=skipped, accuracy=float(np.mean(y_true == y_pred)),
                      top3=top_k_accuracy(proba, classes, y_true, 3))
