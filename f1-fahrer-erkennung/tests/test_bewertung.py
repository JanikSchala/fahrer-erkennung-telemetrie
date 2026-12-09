"""Tests für src/bewertung.py: Kennzahlen und das Bewerten über mehrere Aufteilungen."""
import numpy as np
import pandas as pd
import pytest

from src.aufbereitung import merkmalsmatrix
from src.aufteilung import je_rennen_ein_test
from src.bewertung import (anteil_unter_den_besten, genauigkeit_haeufigster_fahrer, genauigkeit_mit_mehrheit,
                           team_genauigkeit,
                           ueber_aufteilungen_bewerten, zufallsniveau)
from src.modelle import modelle_erzeugen
from tests.kuenstliche_daten import kuenstliche_runden


def test_top_k_team_genauigkeit_und_zufallsniveau():
    wahrscheinlichkeiten = np.array([[.6, .3, .1], [.2, .3, .5]])
    klassen = np.array(["A", "B", "C"])
    assert anteil_unter_den_besten(wahrscheinlichkeiten, klassen, np.array(["B", "A"]), anzahl=1) == 0.0
    assert anteil_unter_den_besten(wahrscheinlichkeiten, klassen, np.array(["B", "A"]), anzahl=2) == 0.5
    assert team_genauigkeit(np.array(["A", "B"]), np.array(["B", "B"]), {"A": "T", "B": "T"}) == 1.0
    assert zufallsniveau(np.array(["A", "A", "B"])) == 0.5


def test_haeufigster_fahrer_kommt_aus_dem_training():
    assert genauigkeit_haeufigster_fahrer(np.array(["A", "A", "B"]), np.array(["A", "B", "B", "B"])) == 0.25


def test_bewertung_ueberspringt_fahrer_die_im_training_fehlen():
    runden = kuenstliche_runden(fahrersignal=2.0)
    zusatz = runden[runden["driver"] == "DDD"].copy()
    zusatz["driver"] = "EEE"
    zusatz = zusatz[zusatz["race_id"] == zusatz["race_id"].iloc[0]]          # EEE fährt nur ein Rennen
    beide = pd.concat([runden, zusatz], ignore_index=True)
    ergebnis = ueber_aufteilungen_bewerten(modelle_erzeugen()["lda"], merkmalsmatrix(beide),
                                           beide["driver"].to_numpy(), je_rennen_ein_test(beide))
    assert ergebnis.uebersprungen == len(zusatz) and ergebnis.genauigkeit > 0.8
    assert len(ergebnis.wahre_fahrer) == len(beide) - len(zusatz)
    assert (np.diff(ergebnis.testzeilen) > 0).all()                           # sortiert nach Zeile
    assert ergebnis.wahrscheinlichkeiten.shape == (len(ergebnis.wahre_fahrer), len(ergebnis.klassen))
    assert np.allclose(ergebnis.wahrscheinlichkeiten.sum(axis=1), 1.0)


def test_mit_fahrersignal_hoch_ohne_fahrersignal_niedrig():
    for signal, erwartung in ((2.0, lambda genauigkeit: genauigkeit > 0.9),
                              (0.0, lambda genauigkeit: genauigkeit < 0.4)):
        runden = kuenstliche_runden(fahrersignal=signal)
        ergebnis = ueber_aufteilungen_bewerten(modelle_erzeugen()["logreg_l2"], merkmalsmatrix(runden),
                                               runden["driver"].to_numpy(), je_rennen_ein_test(runden))
        assert erwartung(ergebnis.genauigkeit), (signal, ergebnis.genauigkeit)
        assert ergebnis.top3 >= ergebnis.genauigkeit


def test_parallel_gerechnet_ergibt_dasselbe():
    runden = kuenstliche_runden(fahrersignal=2.0)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    nacheinander = ueber_aufteilungen_bewerten(modelle_erzeugen()["lda"], merkmale, fahrer, je_rennen_ein_test(runden))
    parallel = ueber_aufteilungen_bewerten(modelle_erzeugen()["lda"], merkmale, fahrer, je_rennen_ein_test(runden),
                                           prozesse=2)
    assert np.array_equal(nacheinander.testzeilen, parallel.testzeilen)
    assert np.array_equal(nacheinander.vorhergesagte_fahrer, parallel.vorhergesagte_fahrer)
    assert np.allclose(nacheinander.wahrscheinlichkeiten, parallel.wahrscheinlichkeiten)
    assert nacheinander.uebersprungen == parallel.uebersprungen


def _vorhersagen(gruppen):
    """gruppen: {(rennen, fahrer): [vorhergesagte Kürzel]} als Tabelle wie stage_b_pred_*.csv."""
    return pd.DataFrame([{"race_id": rennen, "driver": fahrer, "pred": vorhersage}
                         for (rennen, fahrer), vorhersagen in gruppen.items() for vorhersage in vorhersagen])


def test_mehrheit_mit_einer_runde_ist_die_einfache_genauigkeit():
    vorhersagen = _vorhersagen({("R1", "A"): ["A", "B", "A", "A"], ("R1", "B"): ["A", "A", "B", "B"]})
    assert genauigkeit_mit_mehrheit(vorhersagen, 1, wiederholungen=2000) == pytest.approx(5 / 8, abs=0.02)


def test_mehrheit_ueber_alle_runden_entscheidet_je_gruppe():
    vorhersagen = _vorhersagen({("R1", "A"): ["A", "B", "A"], ("R1", "B"): ["A", "A", "B"],
                                ("R2", "A"): ["A", "A", "C"]})
    assert genauigkeit_mit_mehrheit(vorhersagen, None) == pytest.approx(2 / 3)


def test_gleichstand_wird_per_los_entschieden_und_kleine_gruppen_fallen_heraus():
    vorhersagen = _vorhersagen({("R1", "A"): ["A", "B"], ("R2", "A"): ["A"]})
    assert genauigkeit_mit_mehrheit(vorhersagen, 2, wiederholungen=4000) == pytest.approx(0.5, abs=0.03)
    assert genauigkeit_mit_mehrheit(vorhersagen, 2, wiederholungen=50) == genauigkeit_mit_mehrheit(
        vorhersagen, 2, wiederholungen=50)                                    # fester Startwert


def test_mehrheit_ohne_gruppe_mit_genug_runden_ist_nan():
    """Im Probelauf bleibt nur jede 5. Runde; reicht keine Gruppe für k Stimmen, kommt NaN statt eines Fehlers."""
    import math
    import pandas as pd
    from src.bewertung import genauigkeit_mit_mehrheit
    vorhersagen = pd.DataFrame({"race_id": ["2022-01"] * 3, "driver": ["AAA"] * 3, "pred": ["AAA", "BBB", "AAA"]})
    assert math.isnan(genauigkeit_mit_mehrheit(vorhersagen, 5))
    assert genauigkeit_mit_mehrheit(vorhersagen, 3) in (0.0, 1.0)
