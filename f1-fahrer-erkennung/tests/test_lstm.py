"""Tests für src/lstm.py: bidirektionales LSTM als scikit-learn-Modell. Winzige Netze auf der CPU; ohne torch übersprungen."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from tests.kuenstliche_daten import kuenstliche_runden

KLEIN = {"versteckt": 8, "epochen": 3, "geraet": "cpu"}


def _daten():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    return runden, merkmalsmatrix(runden), runden["driver"].to_numpy()


def _training_und_test(runden):
    rennen = runden["race_id"].to_numpy()
    testrennen = sorted(set(rennen))[-2:]
    return np.flatnonzero(~np.isin(rennen, testrennen)), np.flatnonzero(np.isin(rennen, testrennen))


def test_lstm_lernt_ueber_zufall():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = LstmKlassifikator(versteckt=16, epochen=15, geraet="cpu").fit(merkmale[training], fahrer[training])
    assert np.mean(modell.predict(merkmale[test]) == fahrer[test]) > 1.5 / len(np.unique(fahrer))


def test_wahrscheinlichkeiten_haben_form_und_summe_und_klassen_sind_die_trainingsfahrer():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = LstmKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training])
    wahrscheinlichkeiten = modell.predict_proba(merkmale[test])
    assert wahrscheinlichkeiten.shape == (len(test), len(np.unique(fahrer[training])))
    assert np.allclose(wahrscheinlichkeiten.sum(axis=1), 1, atol=1e-5)
    assert list(modell.classes_) == sorted(set(fahrer[training]))


def test_gleicher_startwert_gleiche_vorhersagen_auf_cpu():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    erste = LstmKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
    zweite = LstmKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
    assert np.allclose(erste, zweite, atol=1e-5)


def test_clone_und_pickle():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = LstmKlassifikator(**KLEIN)
    assert clone(modell).get_params() == modell.get_params()
    modell.fit(merkmale[training], fahrer[training])
    wieder = pickle.loads(pickle.dumps(modell))
    assert np.allclose(modell.predict_proba(merkmale[test]), wieder.predict_proba(merkmale[test]), atol=1e-5)


def test_falsche_spaltenzahl_gibt_valueerror():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    with pytest.raises(ValueError, match="Rasterspalten"):
        LstmKlassifikator(**KLEIN).fit(np.zeros((10, 7)), np.arange(10) % 2)


def test_lstm_ist_in_modelle_erzeugen_nur_auf_wunsch():
    from src.modelle import modelle_erzeugen
    assert "lstm" not in modelle_erzeugen() and "lstm" not in modelle_erzeugen(mit_cnn=True)
    assert "lstm" in modelle_erzeugen(mit_lstm=True)


def test_lstm_laeuft_in_stufe_b():
    pytest.importorskip("torch")
    from src.lstm import LstmKlassifikator
    from src.stufe_b import stufe_b_rechnen
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    ergebnis = stufe_b_rechnen(runden, {"lstm": LstmKlassifikator(versteckt=8, epochen=2, geraet="cpu")}, "loro",
                               mindestrunden=10)["lstm"]
    assert 0.0 <= ergebnis.genauigkeit <= 1.0 and len(ergebnis.vorhersagen) > 0
