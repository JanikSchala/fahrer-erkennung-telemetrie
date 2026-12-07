import numpy as np

from src.aufbereitung import merkmalsmatrix
from src.models import make_models
from tests.kuenstliche_daten import kuenstliche_runden


def test_all_models_fit_and_predict():
    df = kuenstliche_runden(fahrersignal=2.0)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    for name, m in make_models().items():
        m.fit(X, y)
        assert m.predict(X[:5]).shape == (5,), name
        assert m.predict_proba(X[:5]).shape == (5, 4), name


def test_models_are_reproducible():
    df = kuenstliche_runden(fahrersignal=1.0)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    a = make_models(seed=1)["forest"].fit(X, y).predict_proba(X[:20])
    b = make_models(seed=1)["forest"].fit(X, y).predict_proba(X[:20])
    assert np.allclose(a, b)                     # parallele Bäume: nur Rundungsunterschiede


def test_with_balanced_classes_weights_every_model_kind():
    from src.models import with_balanced_classes
    models = make_models()
    for name in ("logreg_l2", "logreg_l1", "tree", "forest"):
        params = with_balanced_classes(models[name]).get_params()
        key = next(k for k in params if k.endswith("class_weight"))
        assert params[key] == "balanced", name
    assert models["logreg_l2"].get_params()["logisticregression__class_weight"] is None   # Original unverändert


def test_balanced_lda_uses_equal_priors():
    from src.models import with_balanced_classes
    df = kuenstliche_runden(fahrersignal=2.0)
    keep = ~((df["driver"] == "AAA") & (df["lap_number"] > 5))           # AAA nur noch wenige Runden
    X, y = merkmalsmatrix(df[keep]), df.loc[keep, "driver"].to_numpy()
    lda = with_balanced_classes(make_models()["lda"]).fit(X, y)
    assert np.allclose(lda[-1].priors_, 0.25)
    plain = make_models()["lda"].fit(X, y)
    assert not np.allclose(plain[-1].priors_, 0.25)
    assert lda.predict_proba(X[:3]).shape == (3, 4)


def test_with_balanced_classes_rejects_knn():
    import pytest
    from src.models import with_balanced_classes
    with pytest.raises(ValueError):
        with_balanced_classes(make_models()["knn"])
