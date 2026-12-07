"""Tests für src/ergebnisse.py: Zwischenspeichern und die Meldung bei fehlenden Dateien."""
import pandas as pd
import pytest

import src.ergebnisse as ergebnisse
from src.ergebnisse import vorhanden_oder_fehler, zwischengespeichert


def test_zwischengespeichert_rechnet_einmal_und_laedt_danach(tmp_path):
    aufrufe = []

    def berechnen():
        aufrufe.append(1)
        return pd.DataFrame({"a": [1, 2]})
    pfad = tmp_path / "unterordner" / "x.csv"
    erstes = zwischengespeichert(pfad, berechnen)
    zweites = zwischengespeichert(pfad, berechnen)
    assert len(aufrufe) == 1 and pfad.exists()
    assert zweites["a"].tolist() == [1, 2] == erstes["a"].tolist()
    zwischengespeichert(pfad, berechnen, neu_rechnen=True)
    assert len(aufrufe) == 2


def test_fehlende_datei_nennt_datei_und_skript(tmp_path):
    # Review: ohne results/ brachen die Notebooks mit unklarer Meldung ab
    (tmp_path / "stage_c_lda.csv").write_text("a\n1\n")
    vorhanden_oder_fehler("stage_c_lda.csv", ergebnisordner=tmp_path)          # vorhanden: kein Fehler
    with pytest.raises(FileNotFoundError, match=r"stage_b_loro_lda\.csv.*scripts\.rechne_stufe_b"):
        vorhanden_oder_fehler("stage_c_lda.csv", "stage_b_loro_lda.csv", ergebnisordner=tmp_path)


def test_fehlende_aufbereitete_daten_verweisen_auf_notebook_02(tmp_path, monkeypatch):
    monkeypatch.setattr(ergebnisse, "AUFBEREITETE_DATEN", tmp_path / "prepared.parquet")
    with pytest.raises(FileNotFoundError, match="Notebook 02"):
        ergebnisse.vorhanden_oder_fehler("prepared.parquet", ergebnisordner=tmp_path)


def test_fehlende_dateien_der_erweiterung_nennen_ihre_skripte(tmp_path):
    with pytest.raises(FileNotFoundError) as fehler:
        vorhanden_oder_fehler("explore_ext_cross.csv", "explore_traffic.csv", ergebnisordner=tmp_path)
    assert "scripts.erweiterung_daten" in str(fehler.value) and "scripts.erweiterung_verkehr" in str(fehler.value)


def test_herkunft_kennt_die_cnn_dateien(tmp_path):
    with pytest.raises(FileNotFoundError) as fehler:
        vorhanden_oder_fehler("tuning_cnn.csv", "cnn_pruefungen.csv", "stage_b_loro_cnn.csv", ergebnisordner=tmp_path)
    text = str(fehler.value)
    assert "scripts.rechne_tuning_cnn" in text and "scripts.rechne_cnn_pruefungen" in text
    assert "scripts.rechne_stufe_b" in text
