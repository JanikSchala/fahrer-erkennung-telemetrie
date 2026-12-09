"""Auswertungen, die vorher nur in den Notebooks 02 bis 06 standen (jetzt auch im Bericht-Notebook)."""
import numpy as np
import pandas as pd
import pytest

from src.auswertung import (MOTORLIEFERANT, baum_tiefe_eins, nachbar_im_selben_rennen, rest_aufteilen,
                            stufe_a_zusammenfassung, stufe_c_tabellen, teamduelle_nach_rang, verwechslungen)
from src.aufbereitung import rennmittel_abziehen
from src.konstanten import merkmalsspalten
from tests.kuenstliche_daten import kuenstliche_runden


def test_nachbar_im_selben_rennen_findet_den_streckeneffekt():
    runden = kuenstliche_runden(runden_je_fahrer=10)              # Streckeneffekt 2, Fahrersignal 1
    anteil = nachbar_im_selben_rennen(runden, merkmalsspalten(), stichprobe=100)
    assert anteil["rennen"] > 0.9 and 0 < anteil["fahrer_und_rennen"] <= anteil["rennen"]
    ohne_strecke = nachbar_im_selben_rennen(rennmittel_abziehen(runden), merkmalsspalten(), stichprobe=100)
    assert ohne_strecke["rennen"] < anteil["rennen"]


def test_stufe_a_zusammenfassung_verbindet_klassisch_und_cnn(tmp_path):
    for modus in ("same_race_halves", "loro"):
        for endung, modell in (("", "lda"), ("_cnn", "cnn")):
            pd.DataFrame({"model": [modell] * 2, "status": ["ok", "ok"], "accuracy": [0.6, 0.8], "auc": [0.7, 0.9],
                          "race_id": ["2022-02", "2022-03"], "year": [2022, 2022], "team": ["T1", "T1"],
                          "driver_a": ["AAA", "AAA"], "driver_b": ["BBB", "BBB"]}).to_csv(
                tmp_path / f"stage_a_{modus}{endung}.csv", index=False)
    tabelle = stufe_a_zusammenfassung(tmp_path)
    assert set(zip(tabelle["model"], tabelle["mode"])) == {(m, modus) for m in ("lda", "cnn")
                                                           for modus in ("same_race_halves", "loro")}
    assert np.allclose(tabelle["mean_acc"], 0.7)


def test_baum_tiefe_eins_waehlt_je_duell_ein_merkmal():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0))
    gewaehlt = baum_tiefe_eins(runden, ["2022-01"])
    assert len(gewaehlt) > 0 and set(gewaehlt) <= set(merkmalsspalten())


def test_verwechslungen_zaehlt_wahr_gegen_vorhergesagt_nach_team_sortiert():
    runden = pd.DataFrame({"driver": ["AAA", "BBB", "CCC", "CCC"], "team": ["Zeta", "Alpha", "Zeta", "Zeta"]})
    vorhersagen = pd.DataFrame({"driver": ["AAA", "AAA", "BBB", "AAA"], "pred": ["AAA", "BBB", "BBB", "AAA"]})
    tabelle = verwechslungen(vorhersagen, runden, ["AAA", "BBB"])
    assert list(tabelle.index) == ["BBB", "AAA"] == list(tabelle.columns)      # Alpha vor Zeta
    assert tabelle.loc["AAA", "AAA"] == 2 and tabelle.loc["AAA", "BBB"] == 1 and tabelle.loc["BBB", "BBB"] == 1
    assert tabelle.loc["BBB", "AAA"] == 0


def _vorhersagen(zeilen):
    """zeilen: (Jahr, Team, Fahrer, richtig, falsch) → eine Vorhersage je Runde."""
    daten = []
    for jahr, team, fahrer, richtig, falsch in zeilen:
        daten += [{"year": jahr, "team": team, "driver": fahrer, "pred": fahrer}] * richtig
        daten += [{"year": jahr, "team": team, "driver": fahrer, "pred": "XXX"}] * falsch
    return pd.DataFrame(daten)


def test_teamduelle_nach_rang_vergleicht_den_besser_platzierten():
    vorhersagen = _vorhersagen([(2023, "T1", "AAA", 6, 4), (2023, "T1", "BBB", 4, 6),
                                (2023, "T2", "CCC", 5, 5), (2023, "T2", "DDD", 5, 5),      # gleicher Rang: fällt weg
                                (2024, "T3", "EEE", 1, 1)])                                # nur ein Fahrer: fällt weg
    rang = pd.Series({"AAA": 3.0, "BBB": 12.0, "CCC": 7.0, "DDD": 7.0, "EEE": 1.0})
    tabelle = teamduelle_nach_rang(vorhersagen, rang)
    assert len(tabelle) == 1
    zeile = tabelle.iloc[0]
    assert zeile["besser"] == "AAA" and zeile["schlechter"] == "BBB" and bool(zeile["besser_platzierter_vorn"])
    assert zeile["Unterschied"] == pytest.approx(0.2) and not bool(zeile["mehr_runden"])
    assert zeile["Duell"] == "AAA gegen BBB (T1 2023)"


def _wechsel_runden():
    zeilen = []
    for rennen in ("2022-01", "2022-02", "2023-01", "2023-02"):
        for fahrer, team in (("AAA", "Ferrari" if rennen < "2023" else "McLaren"), ("BBB", "McLaren"),
                             ("CCC", "Williams"), ("DDD", "Ferrari"), ("EEE", "Alpine")):
            zeilen += [{"race_id": rennen, "driver": fahrer, "team": team}] * 60
    return pd.DataFrame(zeilen)


def _wechselzeile(**weitere):
    werte = dict(driver="AAA", old_team="Ferrari", new_team="McLaren", first_new_race="2023-01", model="lda",
                 share_as_driver=0.1, share_as_new_team_driver=0.3, share_as_old_team_mate=0.1, share_other=0.5,
                 new_team_drivers="BBB", old_team_mates="DDD", pred_counts="AAA:1 BBB:3 CCC:4 EEE:2",
                 label="AAA: Ferrari → McLaren")
    werte.update(weitere)
    return pd.DataFrame([werte])


def test_rest_aufteilen_teilt_die_uebrigen_vorhersagen_auf():
    wechsel = next(_wechselzeile().itertuples())
    zeile = rest_aufteilen(wechsel, _wechsel_runden(), {"lda": "LDA"})
    # übrige Fahrer: CCC (Williams, Mercedes-Motor wie McLaren) und EEE (Alpine, Renault)
    assert zeile["gleicher Motorlieferant"] == pytest.approx(0.4) and zeile["übrige Fahrer"] == pytest.approx(0.2)
    assert zeile["frühere Fahrer des neuen Teams"] == 0 and zeile["Lieferant"] == MOTORLIEFERANT["McLaren"]
    assert zeile["erwartet Lieferant"] == pytest.approx(0.25) and zeile["Modell"] == "LDA"


def test_stufe_c_tabellen_liest_alle_modelle_und_teilt_den_rest_auf(tmp_path):
    for modell in ("lda", "cnn"):
        _wechselzeile(model=modell).drop(columns="label").assign(seconds=1.0).to_csv(
            tmp_path / f"stage_c_{modell}.csv", index=False)
    ergebnisse, rest = stufe_c_tabellen(_wechsel_runden(), tmp_path)
    assert list(ergebnisse["model"]) == ["lda", "cnn"] and "seconds" not in ergebnisse
    assert list(ergebnisse["label"]) == ["AAA: Ferrari → McLaren"] * 2
    assert list(rest["model"]) == ["lda", "cnn"]
    assert rest["Auto insgesamt"].iloc[0] == pytest.approx(0.3 + 0 + 0.4)


def test_rest_aufteilen_nutzt_im_probelauf_die_kleinere_rundenschwelle(monkeypatch):
    """Im Probelauf bleibt nur jede 5. Runde; die Schwelle von 100 Runden muss mitschrumpfen (rundenschwelle)."""
    runden = _wechsel_runden().iloc[::10]                                      # 6 Runden je Fahrer und Rennen
    monkeypatch.setenv("F1_PROBELAUF", "1")
    zeile = rest_aufteilen(next(_wechselzeile().itertuples()), runden, {"lda": "LDA"})
    assert zeile["gleicher Motorlieferant"] == pytest.approx(0.4) and zeile["übrige Fahrer"] == pytest.approx(0.2)
