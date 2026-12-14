"""Tests für src/fahrer_rang.py: Rangtabelle der Fahrer und Gruppenfarben."""
import pandas as pd
import pytest

from src.abbildungen import GRUPPENFARBEN, fahrer_farben
from src.fahrer_rang import GRUPPEN, fahrer_rang_berechnen, fahrer_rang_laden


def _endstaende():
    # AAA immer vorne, BBB in der Mitte, CCC nur ein Jahr dabei und hinten, DDD erst Top 10, dann Rest;
    # F1 bis F8 füllen die Rangliste, damit BBB auf Platz 5 und DDD auf Platz 11 landen
    zeilen = [("AAA", 2022, 1), ("AAA", 2023, 2), ("BBB", 2022, 5), ("BBB", 2023, 6),
              ("CCC", 2023, 18), ("DDD", 2022, 9), ("DDD", 2023, 13)]
    zeilen += [(f"F{nummer}", 2022, platz) for nummer, platz in enumerate((2, 3, 4, 6, 7, 8, 9, 10), start=1)]
    return pd.DataFrame(zeilen, columns=["driver", "year", "position"])


def test_rang_ist_der_mittlere_endstand_ueber_die_gefahrenen_saisons():
    tabelle = fahrer_rang_berechnen(_endstaende()).set_index("driver")
    assert tabelle.loc["AAA", "mittlerer_rang"] == 1.5
    assert tabelle.loc["CCC", "mittlerer_rang"] == 18          # nur das Jahr, in dem CCC fuhr
    assert tabelle.loc["DDD", "mittlerer_rang"] == 11


def test_gruppen_nach_mittlerem_rang():
    tabelle = fahrer_rang_berechnen(_endstaende()).set_index("driver")
    assert tabelle.loc[["AAA", "BBB", "CCC", "DDD"], "gruppe"].to_dict() == {"AAA": "Top 4", "BBB": "Top 10", "CCC": "Rest", "DDD": "Rest"}
    assert tabelle["gruppe"].value_counts().to_dict() == {"Top 4": 4, "Top 10": 6, "Rest": 2}
    assert list(GRUPPEN) == ["Top 4", "Top 10", "Rest"]


def test_gruppe_folgt_dem_platz_in_der_rangliste_nicht_dem_endstand():
    # PPP hat einen mittleren Endstand über 4, ist aber Vierter der Rangliste und gehört damit zu den Top 4
    endstaende = pd.DataFrame([("VVV", 2022, 1), ("LLL", 2022, 3), ("NNN", 2022, 4), ("PPP", 2022, 4), ("PPP", 2023, 5),
                               ("III", 2022, 5), ("III", 2023, 6)], columns=["driver", "year", "position"])
    gruppe = fahrer_rang_berechnen(endstaende).set_index("driver")["gruppe"]
    assert gruppe["PPP"] == "Top 4" and gruppe["III"] == "Top 10"


def test_gleichstand_an_der_grenze_kommt_in_die_bessere_gruppe():
    endstaende = pd.DataFrame([("AAA", 2022, 1), ("BBB", 2022, 2), ("CCC", 2022, 3), ("DDD", 2022, 4), ("EEE", 2022, 4)],
                              columns=["driver", "year", "position"])
    assert set(fahrer_rang_berechnen(endstaende)["gruppe"]) == {"Top 4"}


def test_gruppenfarben_rot_orange_grau():
    assert GRUPPENFARBEN == {"Top 4": "#d62728", "Top 10": "#ff9f1c", "Rest": "#b3b3b3"}


def test_tabelle_ist_nach_rang_sortiert():
    reihenfolge = fahrer_rang_berechnen(_endstaende())["driver"].tolist()
    assert reihenfolge[0] == "AAA" and reihenfolge[-2:] == ["DDD", "CCC"] and reihenfolge.index("BBB") == 4


def test_fahrer_farben_folgt_der_gruppe_und_unbekannte_sind_grau(tmp_path):
    pfad = tmp_path / "rang.csv"
    fahrer_rang_berechnen(_endstaende()).to_csv(pfad, index=False)
    farben = fahrer_farben(["AAA", "CCC", "XXX"], rang_datei=pfad)
    assert farben == [GRUPPENFARBEN["Top 4"], GRUPPENFARBEN["Rest"], GRUPPENFARBEN["Rest"]]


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
    assert GRUPPENFARBEN["Top 4"] in marke and marke.endswith("AAA: Test") and "●" in marke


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
