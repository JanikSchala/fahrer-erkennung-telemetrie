"""Tests für src/modelle.py: alle Modelle laufen, sind wiederholbar und lassen sich gleich gewichten."""
import numpy as np
import pytest

from src.aufbereitung import merkmalsmatrix
from src.modelle import mit_gleich_gewichteten_fahrern, modelle_erzeugen
from tests.kuenstliche_daten import kuenstliche_runden


def test_alle_modelle_lernen_und_sagen_vorher():
    runden = kuenstliche_runden(fahrersignal=2.0)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    for name, modell in modelle_erzeugen().items():
        modell.fit(merkmale, fahrer)
        assert modell.predict(merkmale[:5]).shape == (5,), name
        assert modell.predict_proba(merkmale[:5]).shape == (5, 4), name


def test_modelle_sind_mit_gleichem_startwert_wiederholbar():
    runden = kuenstliche_runden(fahrersignal=1.0)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    erster_lauf = modelle_erzeugen(zufallsstartwert=1)["forest"].fit(merkmale, fahrer).predict_proba(merkmale[:20])
    zweiter_lauf = modelle_erzeugen(zufallsstartwert=1)["forest"].fit(merkmale, fahrer).predict_proba(merkmale[:20])
    assert np.allclose(erster_lauf, zweiter_lauf)          # parallele Bäume: nur Rundungsunterschiede


def test_gleich_gewichtete_fahrer_fuer_jede_modellart():
    modelle = modelle_erzeugen()
    for name in ("logreg_l2", "logreg_l1", "tree", "forest"):
        einstellungen = mit_gleich_gewichteten_fahrern(modelle[name]).get_params()
        schluessel = next(parameter for parameter in einstellungen if parameter.endswith("class_weight"))
        assert einstellungen[schluessel] == "balanced", name
    assert modelle["logreg_l2"].get_params()["logisticregression__class_weight"] is None   # Original unverändert


def test_gleich_gewichtete_lda_nimmt_gleiche_vorabwahrscheinlichkeiten():
    runden = kuenstliche_runden(fahrersignal=2.0)
    behalten = ~((runden["driver"] == "AAA") & (runden["lap_number"] > 5))       # AAA nur noch wenige Runden
    merkmale, fahrer = merkmalsmatrix(runden[behalten]), runden.loc[behalten, "driver"].to_numpy()
    lda = mit_gleich_gewichteten_fahrern(modelle_erzeugen()["lda"]).fit(merkmale, fahrer)
    assert np.allclose(lda[-1].priors_, 0.25)
    normale_lda = modelle_erzeugen()["lda"].fit(merkmale, fahrer)
    assert not np.allclose(normale_lda[-1].priors_, 0.25)
    assert lda.predict_proba(merkmale[:3]).shape == (3, 4)


def test_gleich_gewichtete_fahrer_gibt_es_fuer_knn_nicht():
    with pytest.raises(ValueError):
        mit_gleich_gewichteten_fahrern(modelle_erzeugen()["knn"])
