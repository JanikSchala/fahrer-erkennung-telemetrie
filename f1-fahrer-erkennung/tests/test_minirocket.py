"""Tests für src/minirocket.py: MiniRocket (zufällige Faltungsfilter) + Ridge-Klassifikator als scikit-learn-Modell."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.minirocket import MiniRocketKlassifikator
from tests.kuenstliche_daten import kuenstliche_runden

KLEIN = {"kernels": 336, "alpha": 10.0}


def _daten():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    return runden, merkmalsmatrix(runden), runden["driver"].to_numpy()


def _training_und_test(runden):
    rennen = runden["race_id"].to_numpy()
    testrennen = sorted(set(rennen))[-2:]
    return np.flatnonzero(~np.isin(rennen, testrennen)), np.flatnonzero(np.isin(rennen, testrennen))


def test_minirocket_lernt_ueber_zufall():
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = MiniRocketKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training])
    assert np.mean(modell.predict(merkmale[test]) == fahrer[test]) > 1.5 / len(np.unique(fahrer))


def test_wahrscheinlichkeiten_haben_form_und_summe_und_klassen_sind_die_trainingsfahrer():
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = MiniRocketKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training])
    wahrscheinlichkeiten = modell.predict_proba(merkmale[test])
    assert wahrscheinlichkeiten.shape == (len(test), len(np.unique(fahrer[training])))
    assert np.allclose(wahrscheinlichkeiten.sum(axis=1), 1, atol=1e-6) and (wahrscheinlichkeiten >= 0).all()
    assert list(modell.classes_) == sorted(set(fahrer[training]))


def test_gleicher_startwert_gleiche_vorhersagen():
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    erste = MiniRocketKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
    zweite = MiniRocketKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
    assert np.allclose(erste, zweite)


def test_clone_und_pickle():
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = MiniRocketKlassifikator(**KLEIN)
    assert clone(modell).get_params() == modell.get_params()
    modell.fit(merkmale[training], fahrer[training])
    wieder = pickle.loads(pickle.dumps(modell))
    assert np.allclose(modell.predict_proba(merkmale[test]), wieder.predict_proba(merkmale[test]))


def test_falsche_spaltenzahl_gibt_valueerror():
    with pytest.raises(ValueError, match="Rasterspalten"):
        MiniRocketKlassifikator(**KLEIN).fit(np.zeros((10, 7)), np.arange(10) % 2)


def test_minirocket_laeuft_in_stufe_b():
    from src.stufe_b import stufe_b_rechnen
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    ergebnis = stufe_b_rechnen(runden, {"minirocket": MiniRocketKlassifikator(**KLEIN)}, "loro",
                               mindestrunden=10)["minirocket"]
    assert 0.0 <= ergebnis.genauigkeit <= 1.0 and len(ergebnis.vorhersagen) > 0
