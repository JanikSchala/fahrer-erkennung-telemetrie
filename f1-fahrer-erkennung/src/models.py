"""Die Modelle aus der Vorlesung, einheitlich als scikit-learn-Pipelines."""
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.konstanten import ZUFALLSSTARTWERT


def make_models(seed: int = ZUFALLSSTARTWERT, n_jobs: int = 1) -> dict[str, BaseEstimator]:
    """Frische, unangepasste Modelle mit den Einstellungen aus dem Tuning (results/tuning_*.csv,
    12 Tuning-Rennen; Test test_models_use_best_tuning_settings hält beides gleich).

    Die Merkmale sind stark korreliert (benachbarte Rasterpunkte), deshalb vor LDA, KNN und der
    L2-Regression eine PCA. Die L1-Regression wählt selbst Merkmale aus und bekommt alle. Bäume brauchen
    weder Skalierung noch PCA. n_jobs gilt nur für den Random Forest; auf dem Server klein halten.
    """
    return {
        "logreg_l2": make_pipeline(StandardScaler(), PCA(0.99, random_state=seed),
                                   LogisticRegression(C=0.001, max_iter=2000, random_state=seed)),
        "logreg_l1": make_pipeline(StandardScaler(),
                                   LogisticRegression(l1_ratio=1.0, solver="saga", C=0.03, max_iter=500,   # l1_ratio=1: reine L1
                                                      random_state=seed)),
        "lda": make_pipeline(StandardScaler(), PCA(0.97, random_state=seed),
                             LinearDiscriminantAnalysis(solver="svd")),
        "knn": make_pipeline(StandardScaler(), PCA(0.8, random_state=seed), KNeighborsClassifier(n_neighbors=5)),
        "tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=seed),
        "forest": RandomForestClassifier(n_estimators=300, max_features=0.05, min_samples_leaf=3,
                                         n_jobs=n_jobs, random_state=seed),
    }


class UniformPriorLDA(LinearDiscriminantAnalysis):
    """LDA mit gleichen A-priori-Wahrscheinlichkeiten für alle Klassen statt ihrer Häufigkeit im Training."""

    def fit(self, X, y):
        n = len(np.unique(y))
        self.priors = np.full(n, 1.0 / n)
        try:
            return super().fit(X, y)
        finally:
            self.priors = None                       # Parameter unverändert lassen, nur priors_ bleibt


def with_balanced_classes(model: BaseEstimator) -> BaseEstimator:
    """Kopie des Modells, die jeden Fahrer gleich gewichtet (gegen das Klassen-Ungleichgewicht).

    Logistische Regression, Baum, Forest: class_weight="balanced". LDA: gleiche A-priori-Wahrscheinlichkeiten.
    KNN kennt keine Klassengewichte (ValueError).
    """
    m = clone(model)
    last = m.steps[-1][1] if isinstance(m, Pipeline) else m
    if isinstance(last, LinearDiscriminantAnalysis):
        new = UniformPriorLDA(**last.get_params())
        if isinstance(m, Pipeline):
            m.steps[-1] = (m.steps[-1][0], new)
            return m
        return new
    if "class_weight" not in last.get_params():
        raise ValueError(f"{type(last).__name__} kennt keine Klassengewichte")
    last.set_params(class_weight="balanced")
    return m
