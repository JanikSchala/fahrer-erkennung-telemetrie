"""Tests für src/stufe_c.py: Teamwechsel finden und Wechsler im neuen Auto erkennen."""
import numpy as np
import pandas as pd

from src.aufbereitung import rennmittel_abziehen
from src.konstanten import einheitlicher_teamname, merkmalsspalten
from src.stufe_c import _aufteilungen_eines_wechsels, hat_team_gewechselt, stufe_c_rechnen, teamwechsel_finden
from tests.kuenstliche_daten import kuenstliche_runden


def test_echter_teamwechsel_wird_gefunden():
    wechsel = teamwechsel_finden(kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)}), mindestrunden=10)
    assert wechsel["driver"].tolist() == ["AAA"] and wechsel.loc[0, "new_team"] == "T2"
    assert wechsel.loc[0, "old_team"] == "T1" and wechsel.loc[0, "first_new_race"] == "2023-01"
    assert wechsel.loc[0, "n_laps_old"] == 60 and wechsel.loc[0, "n_laps_new"] == 60


def test_rueckkehr_ins_alte_team_ist_kein_wechsel():
    # wie Lawson 2025: Racing Bulls -> Red Bull (kurz) -> zurück zu Racing Bulls
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})
    runden.loc[(runden["driver"] == "AAA") & (runden["race_id"] >= runden["race_id"].unique()[4]), "team"] = "T1"
    wechsel = teamwechsel_finden(runden, mindestrunden=10)
    assert (wechsel["new_team"] == "T1").sum() == 0
    assert wechsel["new_team"].tolist() == ["T2"]


def test_wechsel_braucht_auf_beiden_seiten_genug_runden():
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 5)})   # nur ein Rennen (20 Runden) im neuen Team
    assert teamwechsel_finden(runden, mindestrunden=30).empty
    assert len(teamwechsel_finden(runden, mindestrunden=20)) == 1


def test_neuer_teamname_ist_kein_wechsel():
    runden = kuenstliche_runden(anzahl_rennen=6)
    runden_von_aaa = runden["driver"] == "AAA"
    runden.loc[runden_von_aaa, "team"] = np.where(runden.loc[runden_von_aaa, "year"] == 2022, "Alfa Romeo", "Kick Sauber")
    runden["team"] = runden["team"].map(einheitlicher_teamname)
    assert teamwechsel_finden(runden, mindestrunden=10).empty


def test_mit_fahrersignal_folgt_die_vorhersage_dem_fahrer():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10)
    assert ergebnis.loc[0, "share_as_driver"] > 0.8
    assert ergebnis.loc[0, "n_new_laps"] == 60 and ergebnis.loc[0, "chance"] == 0.25


def test_mit_teamsignal_folgt_die_vorhersage_dem_auto():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0, wechsel={"AAA": ("T2", 3)}))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10)
    assert ergebnis.loc[0, "share_as_new_team_driver"] > 0.8 and ergebnis.loc[0, "share_as_driver"] < 0.3


def test_anteile_ergeben_eins_und_alter_kollege_wird_gezaehlt():
    # Runden des Wechslers im neuen Team sehen aus wie die des alten Teamkollegen
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    spalten = merkmalsspalten()
    mittel_von_bbb = runden.loc[runden["driver"] == "BBB", spalten].mean().to_numpy()
    aaa_im_neuen_team = (runden["driver"] == "AAA") & (runden["team"] == "T2")
    runden.loc[aaa_im_neuen_team, spalten] = mittel_von_bbb + np.random.default_rng(1).normal(
        scale=0.3, size=(aaa_im_neuen_team.sum(), len(spalten)))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10)
    anteile = ergebnis.loc[0, ["share_as_driver", "share_as_new_team_driver", "share_as_old_team_mate", "share_other"]]
    assert abs(anteile.sum() - 1) < 1e-9 and ergebnis.loc[0, "share_as_old_team_mate"] > 0.8


def test_nie_testen_entfernt_testrunden():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10, nie_testen=["2023-01"])
    assert ergebnis.loc[0, "n_new_laps"] == 40


def test_parallel_gerechnet_ergibt_dasselbe():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0, wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)}))
    nacheinander = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10, prozesse=1)
    parallel = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10, prozesse=2)
    assert len(nacheinander) == 2
    pd.testing.assert_frame_equal(nacheinander, parallel)


def test_zaehlung_der_vorhersagen_deckt_alle_testrunden_ab():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10)
    zaehlung = dict(eintrag.split(":") for eintrag in ergebnis.loc[0, "pred_counts"].split())
    assert sum(int(anzahl) for anzahl in zaehlung.values()) == ergebnis.loc[0, "n_new_laps"]
    assert int(zaehlung["AAA"]) / ergebnis.loc[0, "n_new_laps"] == ergebnis.loc[0, "share_as_driver"]


def _erster_wechsel_und_seine_runden(runden):
    wechsel = teamwechsel_finden(runden, mindestrunden=10).iloc[0]
    im_neuen_team = ((runden["driver"] == wechsel.driver) & (runden["team"] == wechsel.new_team)
                     & (runden["race_id"] >= wechsel.first_new_race)).to_numpy()
    return wechsel, im_neuen_team


def test_aufteilungen_eines_wechsels_trainieren_nie_auf_einem_testrennen():
    # Review: Runden des neuen Teamkollegen aus dem Testrennen durften nicht im Training sein
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})          # 4 Rennen im neuen Team
    wechsel, im_neuen_team = _erster_wechsel_und_seine_runden(runden)
    aufteilungen = _aufteilungen_eines_wechsels(runden, wechsel, nie_testen={"2023-02"}, anzahl_gruppen=2)
    assert len(aufteilungen) == 2
    rennen = runden["race_id"].to_numpy()
    for training, test in aufteilungen:
        assert not set(rennen[training]) & set(rennen[test])
        assert not (training & im_neuen_team).any() and (test <= im_neuen_team).all()
    getestet = np.logical_or.reduce([test for _, test in aufteilungen])
    assert (getestet == (im_neuen_team & (rennen != "2023-02"))).all()          # Tuning-Rennen nie im Test


def test_aufteilungen_ohne_gruppen_sind_die_fruehere_variante():
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})
    wechsel, im_neuen_team = _erster_wechsel_und_seine_runden(runden)
    (training, test), = _aufteilungen_eines_wechsels(runden, wechsel, nie_testen=set(), anzahl_gruppen=None)
    assert (training == ~im_neuen_team).all() and (test == im_neuen_team).all()


def test_rennen_gruppen_zaehlen_alle_testrunden():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 2)}))
    ergebnis = stufe_c_rechnen(runden, "logreg_l2", mindestrunden=10, rennen_gruppen=2)
    assert ergebnis.loc[0, "n_new_laps"] == 80 and ergebnis.loc[0, "race_folds"] == 2
    assert ergebnis.loc[0, "share_as_driver"] > 0.8


def test_teamwechsel_je_runde_gegen_das_letzte_team_des_vorjahres():
    # 6 Rennen, 3 je Jahr: 2022-01..03, 2023-01..03. AAA wechselt ab Rennen 4 (2023-02) zu T2 (wie Tsunoda 2025),
    # CCC fährt 2023-01 kurz für T1 und kehrt zurück (wie Lawson 2025), BBB bleibt.
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 4)})
    runden.loc[(runden["driver"] == "CCC") & (runden["race_id"] == "2023-01"), "team"] = "T1"
    runden_2023 = runden[runden["year"] == 2023]
    gewechselt = pd.Series(hat_team_gewechselt(runden_2023, runden, 2023), index=runden_2023.index)
    je_rennen = runden_2023.assign(gewechselt=gewechselt).groupby(["driver", "race_id"])["gewechselt"].all()
    assert not je_rennen[("AAA", "2023-01")] and je_rennen[("AAA", "2023-02")] and je_rennen[("AAA", "2023-03")]
    assert je_rennen[("CCC", "2023-01")] and not je_rennen[("CCC", "2023-02")]
    assert not je_rennen.loc["BBB"].any()


def test_fahrer_ohne_vorjahr_gilt_nicht_als_gewechselt():
    runden = kuenstliche_runden(anzahl_rennen=6)
    runden = runden[~((runden["driver"] == "DDD") & (runden["year"] == 2022))]
    runden_2023 = runden[runden["year"] == 2023]
    assert not hat_team_gewechselt(runden_2023, runden, 2023)[(runden_2023["driver"] == "DDD").to_numpy()].any()


def test_wechsel_brauchen_im_probelauf_ein_fuenftel_der_runden(monkeypatch):
    runden = kuenstliche_runden(runden_je_fahrer=10, wechsel={"AAA": ("T2", 4)})   # je Team 30 Runden
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    assert teamwechsel_finden(runden).empty
    monkeypatch.setenv("F1_PROBELAUF", "1")
    assert list(teamwechsel_finden(runden)["driver"]) == ["AAA"]
