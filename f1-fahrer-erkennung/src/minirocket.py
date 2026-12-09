"""MiniRocket als scikit-learn-Modell, zum Vergleich mit dem 1D-CNN (src/cnn.py) und dem LSTM (src/lstm.py).

MiniRocket (Dempster et al. 2021) wandelt jede Runde mit festen, nicht trainierten Faltungsfiltern in rund 10.000
Zahlen um; darauf lernt nur noch ein Ridge-Klassifikator. Es gibt kein Netz und keine Epochen. Die Umwandlung
kommt aus aeon (numba), die Standardisierung je Kanal und die Eingabe sind dieselben wie beim CNN.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from src.cnn import rundenprofile
from src.konstanten import ZUFALLSSTARTWERT

STANDARD_FILTER = 9996            # MiniRocket rundet auf ein Vielfaches von 84 ab


class MiniRocketKlassifikator(ClassifierMixin, BaseEstimator):
    """MiniRocket-Umwandlung der vier Kanäle einer Runde, danach standardisieren und Ridge-Klassifikator.

    kernels: Zahl der Merkmale nach der Umwandlung; alpha: Stärke der Ridge-Strafe (größer = glatter).
    predict_proba ist ein Softmax über die Ridge-Werte: gut zum Ordnen (Top-3), nicht kalibriert.
    """

    def __init__(self, kernels: int = STANDARD_FILTER, alpha: float = 1000.0, startwert: int = ZUFALLSSTARTWERT):
        self.kernels = kernels
        self.alpha = alpha
        self.startwert = startwert

    def _umwandeln(self, X):
        return self.rocket_.transform(((rundenprofile(X) - self.mittel_) / self.streuung_).astype(np.float32))

    def fit(self, X, y):
        from aeon.transformations.collection.convolution_based import MiniRocket
        profile = rundenprofile(X)
        self.mittel_ = profile.mean(axis=(0, 2), keepdims=True)
        self.streuung_ = profile.std(axis=(0, 2), keepdims=True) + 1e-6
        self.rocket_ = MiniRocket(n_kernels=self.kernels, random_state=self.startwert, n_jobs=1)
        self.rocket_.fit(((profile - self.mittel_) / self.streuung_).astype(np.float32))
        merkmale = self._umwandeln(X)
        self.skala_ = StandardScaler().fit(merkmale)
        self.ridge_ = RidgeClassifier(alpha=self.alpha).fit(self.skala_.transform(merkmale), np.asarray(y))
        self.classes_ = self.ridge_.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        werte = self.ridge_.decision_function(self.skala_.transform(self._umwandeln(X)))
        if werte.ndim == 1:                                           # zwei Klassen: ein Wert je Runde
            werte = np.column_stack([-werte, werte])
        werte = werte - werte.max(axis=1, keepdims=True)
        potenz = np.exp(werte)
        return potenz / potenz.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
