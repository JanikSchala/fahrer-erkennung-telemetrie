"""Tests für src/fahrer_rang.py: Rangtabelle der Fahrer und Gruppenfarben."""
import pandas as pd
import pytest

from src.abbildungen import GRUPPENFARBEN, fahrer_farben
from src.fahrer_rang import GRUPPEN, fahrer_rang_berechnen, fahrer_rang_laden


def _endstaende():
    # AAA immer vorne, BBB in der Mitte, CCC nur ein Jahr dabei und hinten, DDD erst Top 10, dann Rest
    zeilen = [("AAA", 2022, 1), ("AAA", 2023, 2), ("BBB", 2022, 5), ("BBB", 2023, 6),
              ("CCC", 2023, 18), ("DDD", 2022, 9), ("DDD", 2023, 13)]
    return pd.DataFrame(zeilen, columns=["driver", "year", "position"])


def test_rang_ist_der_mittlere_endstand_ueber_die_gefahrenen_saisons():
    tabelle = fahrer_rang_berechnen(_endstaende()).set_index("driver")
    assert tabelle.loc["AAA", "mittlerer_rang"] == 1.5
    assert tabelle.loc["CCC", "mittlerer_rang"] == 18          # nur das Jahr, in dem CCC fuhr
    assert tabelle.loc["DDD", "mittlerer_rang"] == 11


def test_gruppen_nach_mittlerem_rang():
    tabelle = fahrer_rang_berechnen(_endstaende()).set_index("driver")
    assert tabelle["gruppe"].to_dict() == {"AAA": "Top 5", "BBB": "Top 10", "CCC": "Rest", "DDD": "Rest"}
    assert list(GRUPPEN) == ["Top 5", "Top 10", "Rest"]


def test_tabelle_ist_nach_rang_sortiert():
    assert fahrer_rang_berechnen(_endstaende())["driver"].tolist() == ["AAA", "BBB", "DDD", "CCC"]


def test_fahrer_farben_folgt_der_gruppe_und_unbekannte_sind_grau(tmp_path):
    pfad = tmp_path / "rang.csv"
    fahrer_rang_berechnen(_endstaende()).to_csv(pfad, index=False)
    farben = fahrer_farben(["AAA", "CCC", "XXX"], rang_datei=pfad)
    assert farben == [GRUPPENFARBEN["Top 5"], GRUPPENFARBEN["Rest"], GRUPPENFARBEN["Rest"]]


def test_fehlende_rangdatei_nennt_notebook_02(tmp_path):
    with pytest.raises(FileNotFoundError, match="02_aufbereitung"):
        fahrer_rang_laden(tmp_path / "gibt_es_nicht.csv")


def _rangdatei(tmp_path):
    pfad = tmp_path / "rang.csv"
    fahrer_rang_berechnen(_endstaende()).to_csv(pfad, index=False)
    return pfad


def test_fahrer_marke_ist_ein_farbiger_punkt_vor_dem_text(tmp_path):
    from src.abbildungen import fahrer_marke
    marke = fahrer_marke("AAA", "AAA: Test", rang_datei=_rangdatei(tmp_path))
    assert GRUPPENFARBEN["Top 5"] in marke and marke.endswith("AAA: Test") and "●" in marke


def test_farbe_des_bestplatzierten_nimmt_die_beste_gruppe_des_paars(tmp_path):
    from src.abbildungen import farbe_des_bestplatzierten
    assert farbe_des_bestplatzierten(["CCC", "BBB"], rang_datei=_rangdatei(tmp_path)) == GRUPPENFARBEN["Top 10"]
    assert farbe_des_bestplatzierten(["CCC", "XXX"], rang_datei=_rangdatei(tmp_path)) == GRUPPENFARBEN["Rest"]


def test_rang_legende_nennt_alle_gruppen():
    import plotly.graph_objects as go
    from src.abbildungen import rang_legende
    abbildung = rang_legende(go.Figure())
    text = abbildung.layout.annotations[0].text
    assert all(gruppe in text for gruppe in GRUPPEN) and all(farbe in text for farbe in GRUPPENFARBEN.values())
