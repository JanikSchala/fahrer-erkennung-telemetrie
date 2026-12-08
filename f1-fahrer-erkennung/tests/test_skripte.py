"""Schutz beim Umbenennen der Skripte: Jedes Skript schreibt seine Ergebnisse weiter unter denselben
Dateinamen (sonst rechnet der Server teure Läufe neu), und die Herkunftstabelle nennt nur Skripte, die es gibt."""
from pathlib import Path

import pytest

from src.ergebnisse import HERKUNFT
from src.konstanten import PROJEKTORDNER

SKRIPTORDNER = PROJEKTORDNER / "scripts"

# Je Skript die Teile von Dateinamen und Abschnittsnamen, die schon vor dem Umbenennen so im Skript standen
DATEINAMEN_JE_SKRIPT = {
    "rechne_tuning.py": ['"tuning_nuisance_"', '"tuning_teamrel_"', '"tuning_"', '"_ext"'],
    "rechne_tuning_stufe_a.py": ['f"tuning_stage_a_{', '"_ext"', '"same_race_halves"', '"loro"'],
    "rechne_stufe_a.py": ['f"stage_a_{', 'f"tuning_stage_a_{', '"same_race_halves"', '"loro"', '_cnn.csv"'],
    "rechne_stufe_b.py": ['f"stage_b_{', 'f"stage_b_pred_{', '"stage_b_shuffle_logreg_l2.csv"', '"tuning_nuisance_"',
                          '"tuning_teamrel_"', '"loro_balanced"', '"loro_nuisance"', '"season_nuisance"',
                          'f"channels_{', 'f"grid_{', '"align"', '"fuel_trend_lda"', '"fuel_none"', '"loro_teamrel"',
                          '"season_teamrel"', '"speed_throttle_brake"', '"all_channels"', '"main"', '"balanced"',
                          '"nuisance"', '"season"', '"shuffle"', '"channels"', '"grid"', '"fuel"', '"teamrel"',
                          '"--mit-cnn"'],
    "rechne_stufe_c.py": ['f"stage_c_{', 'f"stage_c_samerace_{'],
    "rechne_interpretation.py": ['"importance_forest.csv"', '"lasso_coef.csv"', '"lasso_coef_by_driver.csv"',
                                 '"learning_curve.csv"', '"lda_projection.csv"', '"importance"', '"lasso"',
                                 '"curve"', '"projection"'],
    "rechne_tuning_cnn.py": ['"tuning_cnn.csv"'],
    "rechne_cnn_pruefungen.py": ['"cnn_pruefungen.csv"', '"cnn_saliency.csv"'],
    "erweiterung_verkehr.py": ['"explore_traffic.csv"', '"traffic"'],
    "erweiterung_daten.py": ['f"explore_ext_{', '"era_b"', '"era_c"', '"cross"', '"quali"', '"more_b"',
                             'f"explore_ext_more_b_{', 'f"explore_ext_more_b_pred_{', '"--modelle"',
                             '"features_2018_2021"', '"features_quali"'],
}


@pytest.mark.parametrize("skript", sorted(DATEINAMEN_JE_SKRIPT))
def test_skripte_schreiben_dieselben_dateinamen(skript):
    quelltext = (SKRIPTORDNER / skript).read_text(encoding="utf-8")
    fehlend = [teil for teil in DATEINAMEN_JE_SKRIPT[skript] if teil not in quelltext]
    assert not fehlend, (skript, fehlend)


def test_herkunft_nennt_nur_vorhandene_skripte():
    skripte = [quelle for quelle in HERKUNFT.values() if quelle.startswith("scripts.")]
    assert skripte
    fehlend = [skript for skript in skripte if not (PROJEKTORDNER / (skript.replace(".", "/") + ".py")).exists()]
    assert not fehlend, fehlend


def test_stufe_b_speichern_schreibt_dieselben_dateien_und_spalten(tmp_path, monkeypatch):
    # Review: der Teil-String-Test oben fände einen falsch zusammengesetzten Dateinamen nicht. Hier wird
    # wirklich gespeichert und mit der echten CSV aus results/ verglichen.
    import pandas as pd

    import scripts.rechne_stufe_b as rechne_stufe_b
    from src.aufbereitung import rennmittel_abziehen
    from src.modelle import modelle_erzeugen
    from tests.kuenstliche_daten import kuenstliche_runden

    monkeypatch.setattr(rechne_stufe_b, "ERGEBNISORDNER", tmp_path)
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    modelle = {"lda": modelle_erzeugen()["lda"]}
    rechne_stufe_b.stufe_b_speichern("loro", runden, modelle, "loro", nie_testen=[], prozesse=1,
                                      vorhersagen_speichern=True, mindestrunden=10)
    assert sorted(datei.name for datei in tmp_path.iterdir()) == ["stage_b_loro_lda.csv", "stage_b_pred_loro_lda.csv"]
    for datei in ("stage_b_loro_lda.csv", "stage_b_pred_loro_lda.csv"):
        echte_datei = PROJEKTORDNER / "results" / datei
        if echte_datei.exists():
            assert list(pd.read_csv(tmp_path / datei, nrows=0).columns) == list(pd.read_csv(echte_datei, nrows=0).columns), datei
