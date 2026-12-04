"""Die Modelle aus der Vorlesung, einheitlich als scikit-learn-Pipelines."""
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


def make_models(seed: int = SEED, n_jobs: int = 1) -> dict[str, BaseEstimator]:
    """Frische, unangepasste Modelle.

    Die Merkmale sind stark korreliert (benachbarte Rasterpunkte), deshalb vor LDA, KNN und der
    L2-Regression eine PCA, die 95 % der Varianz behält. Die L1-Regression wählt selbst Merkmale aus
    und bekommt alle. Bäume brauchen weder Skalierung noch PCA.
    """
    return {
        "logreg_l2": make_pipeline(StandardScaler(), PCA(0.95, random_state=seed),
                                   LogisticRegression(C=0.1, max_iter=2000, random_state=seed)),
        "logreg_l1": make_pipeline(StandardScaler(),
                                   LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=500,   # l1_ratio=1: reine L1
                                                      random_state=seed)),
        "lda": make_pipeline(StandardScaler(), PCA(0.95, random_state=seed), LinearDiscriminantAnalysis()),
        "knn": make_pipeline(StandardScaler(), PCA(0.95, random_state=seed), KNeighborsClassifier(n_neighbors=15)),
        "tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=seed),
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=n_jobs, random_state=seed),
    }
