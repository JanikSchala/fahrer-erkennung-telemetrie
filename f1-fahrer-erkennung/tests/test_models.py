import numpy as np

from src.dataset import feature_matrix
from src.models import make_models
from tests.synthetic import make_synthetic


def test_all_models_fit_and_predict():
    df = make_synthetic(driver_signal=2.0)
    X, y = feature_matrix(df), df["driver"].to_numpy()
    for name, m in make_models().items():
        m.fit(X, y)
        assert m.predict(X[:5]).shape == (5,), name
        assert m.predict_proba(X[:5]).shape == (5, 4), name


def test_models_are_reproducible():
    df = make_synthetic(driver_signal=1.0)
    X, y = feature_matrix(df), df["driver"].to_numpy()
    a = make_models(seed=1)["forest"].fit(X, y).predict_proba(X[:20])
    b = make_models(seed=1)["forest"].fit(X, y).predict_proba(X[:20])
    assert np.allclose(a, b)                     # parallele Bäume: nur Rundungsunterschiede
