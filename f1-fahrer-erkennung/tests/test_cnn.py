"""Tests für src/cnn.py: das 1D-CNN als scikit-learn-Modell. Winzige Netze auf der CPU; ohne torch übersprungen."""
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.konstanten import PROJEKTORDNER
from src.modelle import modelle_erzeugen
from tests.kuenstliche_daten import kuenstliche_runden

KLEIN = {"breite": 1, "epochen": 3, "geraet": "cpu"}


def _daten(fahrersignal=3.0):
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=fahrersignal))
    return runden, merkmalsmatrix(runden), runden["driver"].to_numpy()


def _training_und_test(runden):
    rennen = runden["race_id"].to_numpy()
    testrennen = sorted(set(rennen))[-2:]
    return np.flatnonzero(~np.isin(rennen, testrennen)), np.flatnonzero(np.isin(rennen, testrennen))


def test_cnn_lernt_ueber_zufall():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = CnnKlassifikator(breite=1, epochen=15, geraet="cpu").fit(merkmale[training], fahrer[training])
    genauigkeit = np.mean(modell.predict(merkmale[test]) == fahrer[test])
    assert genauigkeit > 1.5 / len(np.unique(fahrer))


def test_wahrscheinlichkeiten_haben_form_und_summe():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    runden, merkmale, fahrer = _daten()
    training, test = _training_und_test(runden)
    modell = CnnKlassifikator(**KLEIN).fit(merkmale[training], fahrer[training])
    wahrscheinlichkeiten = modell.predict_proba(merkmale[test])
    assert wahrscheinlichkeiten.shape == (len(test), len(modell.classes_))
    assert np.allclose(wahrscheinlichkeiten.sum(axis=1), 1.0, atol=1e-5)


def test_klassen_sind_nur_die_trainingsfahrer():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    ohne_aaa = fahrer != "AAA"
    modell = CnnKlassifikator(**KLEIN).fit(merkmale[ohne_aaa], fahrer[ohne_aaa])
    assert list(modell.classes_) == ["BBB", "CCC", "DDD"]
    assert modell.predict_proba(merkmale[:5]).shape == (5, 3)


def test_gleicher_startwert_gleiche_vorhersagen_auf_cpu():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    erster = CnnKlassifikator(**KLEIN, startwert=3).fit(merkmale, fahrer).predict_proba(merkmale[:20])
    zweiter = CnnKlassifikator(**KLEIN, startwert=3).fit(merkmale, fahrer).predict_proba(merkmale[:20])
    assert np.allclose(erster, zweiter, atol=1e-5)


def test_clone_und_pickle():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    modell = CnnKlassifikator(**KLEIN, verschiebung=5)
    assert clone(modell).get_params() == modell.get_params()
    pickle.dumps(modell)
    modell.fit(merkmale, fahrer)
    wieder = pickle.loads(pickle.dumps(modell))
    assert np.allclose(wieder.predict_proba(merkmale[:5]), modell.predict_proba(merkmale[:5]), atol=1e-6)


def test_kleine_trainingsmenge_mit_restschub_von_eins():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    auswahl = np.arange(257)                       # Stapel 256 + ein Stapel mit nur einer Runde
    modell = CnnKlassifikator(**KLEIN, stapelgroesse=256).fit(merkmale[auswahl], fahrer[auswahl])
    assert modell.predict(merkmale[:3]).shape == (3,)
    winzig = CnnKlassifikator(**KLEIN).fit(merkmale[[0, 1, 400, 401]], fahrer[[0, 1, 400, 401]])
    assert winzig.predict_proba(merkmale[:2]).shape[0] == 2


def test_auto_faellt_ohne_gpu_auf_cpu_zurueck():
    torch = pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    if torch.cuda.is_available():
        pytest.skip("GPU vorhanden")
    _, merkmale, fahrer = _daten()
    modell = CnnKlassifikator(breite=1, epochen=1, geraet="auto").fit(merkmale[:100], fahrer[:100])
    assert next(modell.netz_.parameters()).device.type == "cpu"


def test_falsche_spaltenzahl_gibt_valueerror():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    with pytest.raises(ValueError, match="1600"):
        CnnKlassifikator(**KLEIN).fit(merkmale[:, :800], fahrer)


def test_cnn_laeuft_in_stufe_b():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    from src.stufe_b import stufe_b_rechnen
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    ergebnis = stufe_b_rechnen(runden, {"cnn": CnnKlassifikator(breite=1, epochen=2, geraet="cpu")}, "loro",
                               mindestrunden=10)["cnn"]
    assert 0.0 <= ergebnis.genauigkeit <= 1.0 and len(ergebnis.vorhersagen) > 0


def test_modelle_erzeugen_ohne_cnn_braucht_kein_torch():
    assert "cnn" not in modelle_erzeugen()
    befehl = "import sys, src.cnn, src.modelle; src.modelle.modelle_erzeugen(mit_cnn=True); print('torch' in sys.modules)"
    ausgabe = subprocess.run([sys.executable, "-c", befehl], cwd=PROJEKTORDNER, capture_output=True, text=True, check=True)
    assert ausgabe.stdout.strip() == "False"


def test_glaetten_veraendert_konstante_nicht_und_glaettet_spitze():
    from src.cnn import KANALWERTE, glaetten
    konstant = np.full((2, KANALWERTE + 5), 2.0)
    assert np.allclose(glaetten(konstant), konstant)
    spitze = np.zeros((1, KANALWERTE + 5))
    spitze[0, 10] = 5.0
    spitze[0, -1] = 7.0                                  # Kennzahl bleibt unverändert
    geglaettet = glaetten(spitze, fenster=5)
    assert np.isclose(geglaettet[0, :400].max(), 1.0)
    assert np.isclose(geglaettet[0, :400].sum(), 5.0)
    assert geglaettet[0, -1] == 7.0


def test_kanal_abdecken_setzt_nur_diesen_kanal():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator, kanal_abdecken
    _, merkmale, fahrer = _daten()
    modell = CnnKlassifikator(**KLEIN).fit(merkmale, fahrer)
    abgedeckt = kanal_abdecken(merkmale[:5], "brake", modell)
    assert np.allclose(abgedeckt[:, 800:1200], modell.mittel_[0, 2, 0])
    assert np.array_equal(abgedeckt[:, :800], merkmale[:5, :800])
    assert np.array_equal(abgedeckt[:, 1200:], merkmale[:5, 1200:])


def test_saliency_form_und_nicht_negativ():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator, saliency
    _, merkmale, fahrer = _daten()
    modell = CnnKlassifikator(**KLEIN).fit(merkmale[fahrer != "AAA"], fahrer[fahrer != "AAA"])
    karte = saliency(modell, merkmale[:50], fahrer[:50])   # enthält AAA, das übergangen wird
    assert karte.shape == (400, 4)
    assert list(karte.columns) == ["speed", "throttle", "brake", "gear"]
    assert (karte.to_numpy() >= 0).all() and karte.to_numpy().sum() > 0


def test_gegen_team_braucht_teams():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator
    _, merkmale, fahrer = _daten()
    with pytest.raises(ValueError, match="gegen_team braucht teams"):
        CnnKlassifikator(**KLEIN, gegen_team=0.3).fit(merkmale, fahrer)


def test_cnn_mit_besten_einstellungen_liest_die_beste_zeile(tmp_path):
    import pandas as pd
    from src.cnn import CnnKlassifikator, cnn_mit_besten_einstellungen
    pd.DataFrame({"breite": [1, 2], "epochen": [60, 30], "verschiebung": [10, 3],
                  "accuracy": [0.9, 0.8], "seconds": [1.0, 1.0]}).to_csv(tmp_path / "tuning_cnn.csv", index=False)
    modell = cnn_mit_besten_einstellungen(tmp_path, startwert=7)
    assert (modell.breite, modell.epochen, modell.verschiebung, modell.startwert) == (1, 60, 10, 7)
    assert isinstance(modell.breite, int)
    standard = CnnKlassifikator()
    ohne = cnn_mit_besten_einstellungen(tmp_path / "leer")
    assert (ohne.breite, ohne.epochen, ohne.verschiebung) == (standard.breite, standard.epochen, standard.verschiebung)
