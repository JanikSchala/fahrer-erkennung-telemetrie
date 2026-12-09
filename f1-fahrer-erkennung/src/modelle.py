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


def modelle_erzeugen(zufallsstartwert: int = ZUFALLSSTARTWERT, prozesse: int = 1,
                     mit_cnn: bool = False, mit_lstm: bool = False) -> dict[str, BaseEstimator]:
    """Frische, noch nicht trainierte Modelle mit den Einstellungen aus dem Tuning.

    Die Werte stammen aus results/tuning_*.csv (12 Tuning-Rennen); ein Test in den Tuning-Tests
    hält Code und CSV gleich.

    Die Merkmale sind stark korreliert (benachbarte Rasterpunkte), deshalb läuft vor LDA, KNN und der
    L2-Regression eine PCA. Die L1-Regression wählt selbst Merkmale aus und bekommt alle. Bäume brauchen
    weder Skalierung noch PCA. prozesse gilt nur für den Random Forest; auf dem Server klein halten.
    Die Schlüssel des Wörterbuchs (logreg_l2 …) stehen auch in den Namen der Ergebnisdateien.
    mit_cnn=True legt zusätzlich das 1D-CNN an (src/cnn.py), mit_lstm=True ein bidirektionales LSTM (src/lstm.py);
    trainieren braucht torch.
    """
    modelle = {
        "logreg_l2": make_pipeline(StandardScaler(), PCA(0.99, random_state=zufallsstartwert),
                                   LogisticRegression(C=0.001, max_iter=2000, random_state=zufallsstartwert)),
        "logreg_l1": make_pipeline(StandardScaler(),
                                   LogisticRegression(l1_ratio=1.0, solver="saga", C=0.03, max_iter=500,   # l1_ratio=1: reine L1
                                                      random_state=zufallsstartwert)),
        "lda": make_pipeline(StandardScaler(), PCA(0.97, random_state=zufallsstartwert),
                             LinearDiscriminantAnalysis(solver="svd")),
        "knn": make_pipeline(StandardScaler(), PCA(0.8, random_state=zufallsstartwert),
                             KNeighborsClassifier(n_neighbors=5)),
        "tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=zufallsstartwert),
        "forest": RandomForestClassifier(n_estimators=300, max_features=0.05, min_samples_leaf=3,
                                         n_jobs=prozesse, random_state=zufallsstartwert),
    }
    if mit_cnn:
        from src.cnn import CnnKlassifikator
        modelle["cnn"] = CnnKlassifikator(startwert=zufallsstartwert)
    if mit_lstm:
        from src.lstm import LstmKlassifikator
        modelle["lstm"] = LstmKlassifikator(startwert=zufallsstartwert)
    return modelle


class LdaMitGleichenVorwahrscheinlichkeiten(LinearDiscriminantAnalysis):
    """LDA, bei der jeder Fahrer vorab gleich wahrscheinlich ist, statt so häufig wie im Training.

    fit(self, X, y) behält die Namen von scikit-learn, weil scikit-learn die Methode so aufruft.
    """

    def fit(self, X, y):
        anzahl_fahrer = len(np.unique(y))
        self.priors = np.full(anzahl_fahrer, 1.0 / anzahl_fahrer)
        try:
            return super().fit(X, y)
        finally:
            self.priors = None                       # Parameter unverändert lassen, nur priors_ bleibt


def mit_gleich_gewichteten_fahrern(modell: BaseEstimator) -> BaseEstimator:
    """Kopie des Modells, die jeden Fahrer gleich gewichtet, egal wie viele Runden er hat.

    Logistische Regression, Baum, Random Forest: class_weight="balanced". LDA: gleiche
    Vorabwahrscheinlichkeiten. KNN kennt keine Gewichte je Klasse (ValueError).
    """
    kopie = clone(modell)
    letzter_schritt = kopie.steps[-1][1] if isinstance(kopie, Pipeline) else kopie
    if isinstance(letzter_schritt, LinearDiscriminantAnalysis):
        neue_lda = LdaMitGleichenVorwahrscheinlichkeiten(**letzter_schritt.get_params())
        if isinstance(kopie, Pipeline):
            kopie.steps[-1] = (kopie.steps[-1][0], neue_lda)
            return kopie
        return neue_lda
    if "class_weight" not in letzter_schritt.get_params():
        raise ValueError(f"{type(letzter_schritt).__name__} kennt keine Klassengewichte")
    letzter_schritt.set_params(class_weight="balanced")
    return kopie
