"""Bewertung über Splits nach Rennen: Genauigkeit, Top-k, Team-Genauigkeit, Zufallsniveau."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np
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


def evaluate_splits(model: BaseEstimator, X: np.ndarray, y: np.ndarray,
                    splits: Iterable[tuple[np.ndarray, np.ndarray]]) -> EvalResult:
    """Modell je Fold neu anpassen und alle Testrunden sammeln.

    Testrunden eines Fahrers, der im Training dieses Folds nicht vorkommt, kann kein Modell richtig
    vorhersagen; sie werden nicht gewertet, nur gezählt (n_skipped).
    """
    y = np.asarray(y)
    classes = np.unique(y)
    col = {c: i for i, c in enumerate(classes)}
    idx_all, pred_all, proba_all, skipped = [], [], [], 0
    for train, test in splits:
        m = clone(model).fit(X[train], y[train])
        seen = np.isin(y[test], m.classes_)
        skipped += int((~seen).sum())
        test = test[seen]
        if len(test) == 0:
            continue
        p = np.zeros((len(test), len(classes)))
        p[:, [col[c] for c in m.classes_]] = m.predict_proba(X[test])
        idx_all.append(test)
        pred_all.append(m.classes_[np.argmax(p[:, [col[c] for c in m.classes_]], axis=1)])
        proba_all.append(p)
    order = np.argsort(np.concatenate(idx_all))
    test_index = np.concatenate(idx_all)[order]
    y_pred = np.concatenate(pred_all)[order]
    proba = np.vstack(proba_all)[order]
    y_true = y[test_index]
    return EvalResult(y_true=y_true, y_pred=y_pred, proba=proba, classes=classes, test_index=test_index,
                      n_skipped=skipped, accuracy=float(np.mean(y_true == y_pred)),
                      top3=top_k_accuracy(proba, classes, y_true, 3))
