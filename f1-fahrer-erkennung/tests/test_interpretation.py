"""Tests für src/interpretation.py: Lernkurve, Wichtigkeit je Abschnitt, LDA-Projektion, Streuung."""
import numpy as np
import pytest

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.interpretation import lda_projektion, lernkurve_ueber_saisons, streuung_nach_ebene, wichtigkeit_je_abschnitt
from src.konstanten import KANAELE, KENNZAHLEN, merkmalsspalten
from tests.kuenstliche_daten import kuenstliche_runden

DREI_TEAMS = {"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD"), "T3": ("EEE", "FFF")}


def test_lernkurve_hat_drei_zeilen_mit_gleichen_fahrern():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0))
    lernkurve = lernkurve_ueber_saisons(runden, "lda", testjahr=2025, mindestrunden=10)
    assert lernkurve["n_train_seasons"].tolist() == [1, 2, 3] and (lernkurve["test_accuracy"] > 0.8).all()
    assert lernkurve["train_years"].tolist() == ["2024", "2023-2024", "2022-2024"]
    assert (lernkurve["chance"] == 0.25).all() and (lernkurve["n_classes"] == 4).all()


def test_lernkurve_braucht_fahrer_im_testjahr_und_in_der_juengsten_saison():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0)
    runden = runden[~((runden["driver"] == "DDD") & (runden["year"] == 2024))]     # DDD fehlt in der jüngsten Trainingssaison
    lernkurve = lernkurve_ueber_saisons(rennmittel_abziehen(runden), "lda", testjahr=2025, mindestrunden=10)
    assert (lernkurve["n_classes"] == 3).all() and np.allclose(lernkurve["chance"], 1 / 3)


def test_lernkurve_laesst_nie_testen_rennen_im_test_weg():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0))
    alle = lernkurve_ueber_saisons(runden, "lda", testjahr=2025, mindestrunden=10)
    ohne_ein_rennen = lernkurve_ueber_saisons(runden, "lda", testjahr=2025, mindestrunden=10, nie_testen=["2025-01"])
    assert (ohne_ein_rennen["n_test"] == alle["n_test"] / 2).all()


def test_wichtigkeit_je_abschnitt_behaelt_die_summe():
    wichtigkeiten = np.random.default_rng(0).random(1605)
    wichtigkeiten /= wichtigkeiten.sum()
    tabelle = wichtigkeit_je_abschnitt(wichtigkeiten)
    assert len(tabelle) == 1605 and tabelle["importance"].sum() == pytest.approx(1.0)
    assert tabelle["channel"].nunique() == 9 and tabelle["position"].isna().sum() == 5


def test_wichtigkeit_je_abschnitt_reihenfolge_und_positionen():
    tabelle = wichtigkeit_je_abschnitt(np.arange(len(merkmalsspalten()), dtype=float))
    assert tabelle["channel"].iloc[0] == KANAELE[0] and tabelle["channel"].iloc[-1] == KENNZAHLEN[-1]
    gang = tabelle[tabelle["channel"] == "gear"]
    assert gang["position"].min() == 0.0 and gang["position"].max() == 1.0
    assert tabelle.loc[tabelle["channel"] == "brake", "importance"].iloc[0] == 800     # Reihenfolge wie merkmalsspalten()


def test_lda_projektion_hat_die_richtige_form():
    runden = kuenstliche_runden(fahrersignal=2.0)
    koordinaten, anteile = lda_projektion(merkmalsmatrix(runden), runden["driver"].to_numpy())
    assert koordinaten.shape == (len(runden), 2) and anteile.shape == (2,)


def test_autosignal_streut_zwischen_teams():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, fahrer_je_team=DREI_TEAMS,
                                                    fahrersignal=0.0, teamsignal=3.0))
    streuung = streuung_nach_ebene(runden, merkmalsspalten()[:50] + ["thr_mean"]).set_index("feature")
    assert np.allclose(streuung[["team", "driver", "lap"]].sum(axis=1), 1.0)
    assert streuung["team"].mean() > 0.7 and (streuung["driver"] < 0.05).all()


def test_fahrersignal_streut_zwischen_teamkollegen():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, fahrer_je_team=DREI_TEAMS,
                                                    fahrersignal=3.0, teamsignal=0.0))
    streuung = streuung_nach_ebene(runden, merkmalsspalten()[:50]).set_index("feature")
    assert streuung["driver"].mean() > 0.3 and streuung["lap"].mean() < 0.3
