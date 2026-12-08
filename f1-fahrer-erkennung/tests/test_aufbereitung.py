"""Tests für src/aufbereitung.py: Laden, Normieren, Ausrichten und Abziehen von Renn- und Teammitteln."""
import numpy as np
import pandas as pd
import pytest

from src.aufbereitung import (aufbereiten, datenuebersicht, gas_normieren, geeignete_fahrer, kontrollmatrix,
                              merkmale_laden, merkmalsmatrix, raster_vergroebern, rennmittel_abziehen,
                              rennverlauf_abziehen, runden_ausrichten, runden_mit_sensorausfall_entfernen,
                              teammittel_abziehen, teamrelative_merkmale, unpassende_runden_entfernen)
from src.konstanten import BESCHREIBENDE_SPALTEN, KENNZAHLEN, RASTERPUNKTE, merkmalsspalten
from tests.kuenstliche_daten import kuenstliche_runden

GASSPALTEN = [f"throttle_{punkt:03d}" for punkt in range(RASTERPUNKTE)]
TEMPOSPALTEN = [f"speed_{punkt:03d}" for punkt in range(RASTERPUNKTE)]


def test_nach_abzug_des_rennmittels_ist_jedes_rennen_im_mittel_null():
    runden = rennmittel_abziehen(kuenstliche_runden())
    assert runden.groupby("race_id")[merkmalsspalten()].mean().abs().to_numpy().max() < 1e-9


def test_geeignete_fahrer_brauchen_genug_runden_und_saisons():
    runden = kuenstliche_runden()                       # 20 Runden x 6 Rennen = 120 je Fahrer, 2 Saisons
    assert geeignete_fahrer(runden, mindestrunden=100, mindestsaisons=2) == ["AAA", "BBB", "CCC", "DDD"]
    assert geeignete_fahrer(runden, mindestrunden=500) == []
    assert geeignete_fahrer(runden[runden["year"] == 2022], mindestrunden=1, mindestsaisons=2) == []


def test_kontrollmatrix_hat_eine_zeile_je_runde_und_keine_luecken():
    runden = kuenstliche_runden()
    runden.loc[0, "compound"] = None
    runden.loc[1, "tyre_life"] = np.nan
    matrix = kontrollmatrix(runden)
    assert matrix.shape[0] == len(runden) and not np.isnan(matrix).any()


def test_datenuebersicht_nennt_fahrer_unter_der_mindestzahl():
    uebersicht = datenuebersicht(kuenstliche_runden(runden_je_fahrer=5), mindestrunden=300)
    assert set(uebersicht["drivers_below_min"]["driver"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert list(uebersicht["laps_per_driver"].columns[:4]) == ["driver", "laps", "seasons", "races"]


def test_merkmale_laden_vereinheitlicht_teamnamen_und_behaelt_den_rohnamen(tmp_path):
    runden = kuenstliche_runden(anzahl_rennen=1, rennen_je_jahr=1)
    runden["team"] = np.where(runden["team"] == "T1", "AlphaTauri", "RB")
    runden.drop(columns="team_raw").to_parquet(tmp_path / "2022_01.parquet")
    geladen = merkmale_laden(tmp_path)
    assert set(geladen["team"]) == {"Racing Bulls"} and set(geladen["team_raw"]) == {"AlphaTauri", "RB"}
    assert list(geladen.index) == list(range(len(geladen)))


def _mit_gasprofil(runden, vollgas_je_fahrer):
    """Gasprofil: halbe Runde Vollgas auf dem Niveau des Fahrers, sonst 40 %."""
    runden = runden.copy()
    for fahrer, vollgas in vollgas_je_fahrer.items():
        zeilen = runden["driver"] == fahrer
        profil = np.where(np.arange(RASTERPUNKTE) < RASTERPUNKTE // 2, vollgas, 40.0)
        runden.loc[zeilen, GASSPALTEN] = np.tile(profil, (zeilen.sum(), 1))
    return runden


def test_gas_normieren_gleicht_unterschiedlich_geeichte_sensoren_aus():
    runden = _mit_gasprofil(kuenstliche_runden(), {"AAA": 98.0, "BBB": 100.0, "CCC": 99.0, "DDD": 100.0})
    normiert = gas_normieren(runden)
    for fahrer in ("AAA", "BBB", "CCC"):
        assert normiert.loc[normiert["driver"] == fahrer, GASSPALTEN].to_numpy().max() == pytest.approx(100.0)
    runde_a = normiert[normiert["driver"] == "AAA"].iloc[0]
    runde_b = normiert[normiert["driver"] == "BBB"].iloc[0]
    assert runde_a["thr_full"] == pytest.approx(runde_b["thr_full"]) == pytest.approx(0.5)
    assert runde_a["thr_mean"] == pytest.approx(runde_b["thr_mean"], abs=1.0)
    assert normiert[GASSPALTEN].to_numpy().max() <= 100.0


def test_runden_mit_sensorausfall_werden_entfernt():
    runden = kuenstliche_runden()
    runden["brk_mean"], runden["gear_changes"] = 0.15, 40.0          # normale Runden
    runden.loc[[3, 7], "brk_mean"] = 1.0
    runden.loc[11, "gear_changes"] = 0
    assert len(runden_mit_sensorausfall_entfernen(runden)) == len(runden) - 3


def test_kontrollmatrix_zaehlt_den_text_none_als_unbekannte_mischung():
    runden = kuenstliche_runden()
    runden["compound"] = "SOFT"
    runden.loc[0, "compound"] = None
    runden.loc[1, "compound"] = "None"              # so steht es in den echten Parquet-Dateien
    matrix = kontrollmatrix(runden)
    assert matrix.shape[1] == 6 + 2 + 8             # 6 feste Mischungen + Reifenalter, Rundennummer + 7 Zeiten/Speed-Traps + DRS
    assert matrix[0, 5] == 1.0 and matrix[1, 5] == 1.0                    # Spalte UNKNOWN


def test_kontrollmatrix_misst_zeiten_relativ_zum_rennen_und_fuellt_luecken():
    runden = kuenstliche_runden()
    runden.loc[runden["race_id"] == runden["race_id"].iloc[0], "sector1_s"] += 100.0   # langsame Strecke
    runden.loc[5, "trap_st"] = np.nan
    matrix = kontrollmatrix(runden)
    sektor1 = matrix[:, -8]
    mittel_je_rennen = pd.Series(sektor1).groupby(runden["race_id"].to_numpy()).mean()
    assert np.allclose(mittel_je_rennen, 0.0, atol=1e-9)                  # Streckeneffekt ist heraus
    assert not np.isnan(matrix).any()


def test_raster_vergroebern_mittelt_bloecke_und_laesst_gaenge_ganzzahlig():
    runden = kuenstliche_runden()
    runden[TEMPOSPALTEN] = np.arange(RASTERPUNKTE, dtype=float)
    runden[[f"gear_{punkt:03d}" for punkt in range(RASTERPUNKTE)]] = np.repeat([3.0, 4.0], RASTERPUNKTE // 2)
    grob = raster_vergroebern(runden, 100)
    assert grob.filter(regex=r"^speed_\d+$").shape[1] == 100 and "speed_100" not in grob
    assert grob["speed_000"].iloc[0] == pytest.approx(np.mean(np.arange(RASTERPUNKTE // 100)))   # Blockmittel
    assert set(np.unique(grob.filter(regex=r"^gear_\d+$").to_numpy())) == {3.0, 4.0}           # Gang bleibt Stufe
    assert grob[list(BESCHREIBENDE_SPALTEN)].equals(runden[list(BESCHREIBENDE_SPALTEN)])       # Beschreibung unverändert
    assert set(merkmalsspalten(rasterpunkte=100)) <= set(grob.columns)


def test_aufbereitung_richtet_sich_nach_dem_raster_der_tabelle():
    grob = raster_vergroebern(kuenstliche_runden(), 100)
    assert merkmalsmatrix(grob).shape[1] == 405
    aufbereitet = aufbereiten(grob)
    assert aufbereitet.groupby("race_id")[merkmalsspalten(rasterpunkte=100)].mean().abs().to_numpy().max() < 1e-9


def _mit_tempoprofil(runden):
    """Alle Runden: gleiche Sinuskurve plus etwas Rauschen (wie echte, gut ausgerichtete Runden)."""
    runden = runden.copy()
    grundkurve = 200 + 80 * np.sin(np.linspace(0, 6 * np.pi, RASTERPUNKTE))
    rauschen = np.random.default_rng(1).normal(scale=3, size=(len(runden), RASTERPUNKTE))
    runden[TEMPOSPALTEN] = grundkurve + rauschen
    return runden


def test_unpassende_runden_entfernen_wirft_erste_runde_und_verschobene_runden_raus():
    runden = _mit_tempoprofil(kuenstliche_runden())
    runden.loc[0, "lap_number"] = 1                                       # stehender Start
    runden.loc[5, TEMPOSPALTEN] = runden.loc[5, TEMPOSPALTEN].to_numpy()[::-1]   # falsch ausgerichtete Runde
    behalten = unpassende_runden_entfernen(runden)
    assert len(behalten) == len(runden) - 2
    assert 1 not in behalten["lap_number"].tolist()
    assert "align_corr" in behalten and behalten["align_corr"].min() >= 0.9


def test_unpassende_runden_entfernen_achtet_nicht_auf_den_fahrernamen():
    runden = _mit_tempoprofil(kuenstliche_runden())
    vertauscht = runden.assign(driver=np.random.default_rng(2).permutation(runden["driver"].to_numpy()))
    assert unpassende_runden_entfernen(runden)["align_corr"].equals(
        unpassende_runden_entfernen(vertauscht)["align_corr"])


def test_gas_normieren_arbeitet_je_runde_ohne_den_fahrernamen():
    runden = _mit_gasprofil(kuenstliche_runden(), {"AAA": 98.0, "BBB": 100.0, "CCC": 99.0, "DDD": 100.0})
    erste_runde = runden.index[runden["driver"] == "AAA"][0]
    runden.loc[erste_runde, GASSPALTEN] = runden.loc[erste_runde, GASSPALTEN].to_numpy() * (97.0 / 98.0)   # anderes Plateau
    normiert = gas_normieren(runden)
    assert normiert.loc[erste_runde, GASSPALTEN].max() == pytest.approx(100.0)       # jede Runde für sich
    assert normiert.loc[erste_runde, "throttle_level"] == pytest.approx(97.0)
    vertauscht = runden.assign(driver=np.random.default_rng(3).permutation(runden["driver"].to_numpy()))
    assert gas_normieren(vertauscht)[GASSPALTEN].equals(normiert[GASSPALTEN])        # Fahrername spielt keine Rolle


def test_kontrollmatrix_hat_fuer_jede_teilmenge_dieselben_spalten():
    """Training und Test werden getrennt umgewandelt: Die Spalten müssen gleich bleiben, auch wenn Mischungen fehlen."""
    runden = kuenstliche_runden()
    runden["compound"] = "SOFT"
    runden.loc[runden.index[:10], "compound"] = "INTERMEDIATE"
    alle, teilmenge = kontrollmatrix(runden), kontrollmatrix(runden.iloc[20:])    # Teilmenge ohne INTERMEDIATE
    assert alle.shape[1] == teilmenge.shape[1]
    assert np.allclose(alle[20:, :6], teilmenge[:, :6])                            # One-Hot gleich


def _mit_kraftstoff_trend(runden, steigung=0.05):
    """Jedes Merkmal steigt linear mit der Rundennummer (Kraftstoff), dazu ein fester Versatz je Fahrer."""
    runden = runden.copy()
    spalten = merkmalsspalten()
    versatz = runden["driver"].map({"AAA": 1.0, "BBB": -1.0, "CCC": 0.5, "DDD": -0.5}).to_numpy()
    zufall = np.random.default_rng(4)
    runden[spalten] = (steigung * runden["lap_number"].to_numpy()[:, None] + versatz[:, None]
                       + zufall.normal(scale=0.1, size=(len(runden), len(spalten))))
    return runden


def test_rennverlauf_abziehen_entfernt_den_trend_und_behaelt_den_fahrerunterschied():
    bereinigt = rennverlauf_abziehen(_mit_kraftstoff_trend(kuenstliche_runden()))
    spalte = merkmalsspalten()[0]
    for _, rennen in bereinigt.groupby("race_id"):
        assert abs(rennen[spalte].mean()) < 1e-9                                     # Rennmittel ist weg
        assert abs(np.corrcoef(rennen["lap_number"], rennen[spalte])[0, 1]) < 1e-6   # Trend über die Runden ist weg
    mittel_je_fahrer = bereinigt.groupby("driver")[spalte].mean()
    assert mittel_je_fahrer["AAA"] - mittel_je_fahrer["BBB"] == pytest.approx(2.0, abs=0.1)   # Fahrerunterschied bleibt


def test_rennverlauf_abziehen_achtet_nicht_auf_den_fahrernamen():
    runden = _mit_kraftstoff_trend(kuenstliche_runden())
    vertauscht = runden.assign(driver=np.random.default_rng(5).permutation(runden["driver"].to_numpy()))
    spalten = merkmalsspalten()
    assert np.allclose(rennverlauf_abziehen(runden)[spalten], rennverlauf_abziehen(vertauscht)[spalten])


def test_aufbereiten_zieht_den_kraftstoff_trend_standardmaessig_ab():
    runden = _mit_tempoprofil(_mit_kraftstoff_trend(kuenstliche_runden()))
    runden["brk_mean"], runden["gear_changes"] = 0.15, 40.0
    aufbereitet = aufbereiten(runden)
    for _, rennen in aufbereitet.groupby("race_id"):
        assert abs(np.corrcoef(rennen["lap_number"], rennen["speed_010"])[0, 1]) < 1e-6


def test_runden_ausrichten_macht_eine_kleine_verschiebung_in_allen_kanaelen_rueckgaengig():
    runden = _mit_tempoprofil(kuenstliche_runden())
    spalten_je_kanal = {kanal: [f"{kanal}_{punkt:03d}" for punkt in range(RASTERPUNKTE)] for kanal in ("speed", "gear")}
    vorher = {kanal: runden.loc[7, spalten].to_numpy(dtype=float) for kanal, spalten in spalten_je_kanal.items()}
    for kanal, spalten in spalten_je_kanal.items():
        runden.loc[7, spalten] = np.roll(vorher[kanal], 2)                  # um 2 Punkte versetzt
    ausgerichtet = runden_ausrichten(runden, hoechste_verschiebung=3)
    assert ausgerichtet.loc[7, "align_shift"] == -2
    for kanal, spalten in spalten_je_kanal.items():
        assert np.allclose(ausgerichtet.loc[7, spalten].to_numpy(dtype=float), vorher[kanal])
    assert (ausgerichtet.drop(index=7)["align_shift"].abs() <= 3).all()
    assert ausgerichtet[list(KENNZAHLEN)].equals(runden[list(KENNZAHLEN)])


def test_runden_ausrichten_achtet_nicht_auf_den_fahrernamen():
    runden = _mit_tempoprofil(kuenstliche_runden())
    vertauscht = runden.assign(driver=np.random.default_rng(3).permutation(runden["driver"].to_numpy()))
    assert runden_ausrichten(runden)["align_shift"].equals(runden_ausrichten(vertauscht)["align_shift"])


def test_aufbereiten_mit_ausrichten_ergaenzt_die_spalte_der_verschiebung():
    runden = _mit_tempoprofil(kuenstliche_runden())
    assert "align_shift" in aufbereiten(runden, ausrichten=True) and "align_shift" not in aufbereiten(runden)


def test_runden_ausrichten_laeuft_auch_mit_copy_on_write():
    runden = _mit_tempoprofil(kuenstliche_runden())
    runden.loc[3, TEMPOSPALTEN] = np.roll(runden.loc[3, TEMPOSPALTEN].to_numpy(dtype=float), 1)
    with pd.option_context("mode.copy_on_write", True):        # Standard ab pandas 3
        assert runden_ausrichten(runden).loc[3, "align_shift"] == -1


def test_nach_abzug_des_teammittels_ist_jedes_team_im_rennen_im_mittel_null():
    bereinigt = teammittel_abziehen(kuenstliche_runden())
    mittel = bereinigt.groupby(["race_id", "team"])[merkmalsspalten()].mean()
    assert np.allclose(mittel.to_numpy(), 0, atol=1e-9)


def test_teammittel_abziehen_achtet_nicht_auf_den_fahrernamen():
    runden = kuenstliche_runden()
    vertauscht = runden.assign(driver=runden.groupby(["race_id", "team"])["driver"].transform(
        lambda fahrer: np.random.default_rng(4).permutation(fahrer.to_numpy())))
    original = teammittel_abziehen(runden, teams_mit_einem_fahrer_entfernen=False)
    gemischt = teammittel_abziehen(vertauscht, teams_mit_einem_fahrer_entfernen=False)
    assert np.allclose(original[merkmalsspalten()].to_numpy(), gemischt[merkmalsspalten()].to_numpy())


def test_teammittel_abziehen_entfernt_teams_mit_nur_einem_fahrer():
    runden = kuenstliche_runden()
    runden = runden[~((runden["driver"] == "BBB") & (runden["race_id"] == "2022-01"))]
    bereinigt = teammittel_abziehen(runden)
    assert not ((bereinigt["race_id"] == "2022-01") & (bereinigt["team"] == "T1")).any()
    assert (bereinigt["team_n_drivers"] >= 2).all()
    behalten = teammittel_abziehen(runden, teams_mit_einem_fahrer_entfernen=False)
    assert ((behalten["race_id"] == "2022-01") & (behalten["team"] == "T1")).sum() == 20


def test_teamrelative_merkmale_behalten_fahrer_mit_ungeeignetem_teamkollegen():
    # Review: Teammittel über alle Fahrer bilden (das Auto), erst danach auf die geeigneten Fahrer filtern
    runden = kuenstliche_runden(anzahl_rennen=4)
    relativ = teamrelative_merkmale(runden, ["AAA", "CCC", "DDD"])          # BBB (Teamkollege von AAA) nicht geeignet
    assert set(relativ["driver"]) == {"AAA", "CCC", "DDD"} and (relativ["driver"] == "AAA").sum() == 80
    alle = teammittel_abziehen(runden)
    spalte = merkmalsspalten()[0]
    assert np.allclose(relativ.loc[relativ["driver"] == "AAA", spalte].to_numpy(),
                       alle.loc[alle["driver"] == "AAA", spalte].to_numpy())
    assert relativ.index.equals(pd.RangeIndex(len(relativ)))


def test_merkmale_laden_duennt_nur_im_probelauf_aus(tmp_path, monkeypatch):
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    runden = kuenstliche_runden(runden_je_fahrer=10)
    runden.drop(columns="team_raw").to_parquet(tmp_path / "alle.parquet")
    assert len(merkmale_laden(tmp_path)) == len(runden)
    monkeypatch.setenv("F1_PROBELAUF", "1")
    duenn = merkmale_laden(tmp_path)
    assert (duenn.groupby(["race_id", "driver"]).size() == 2).all()
    assert set(duenn["race_id"]) == set(runden["race_id"]) and list(duenn.index) == list(range(len(duenn)))


def test_geeignete_fahrer_brauchen_im_probelauf_ein_fuenftel_der_runden(monkeypatch):
    runden = kuenstliche_runden(runden_je_fahrer=12)          # 6 Rennen in 2 Saisons: 72 Runden je Fahrer
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    assert geeignete_fahrer(runden, mindestrunden=300) == []
    monkeypatch.setenv("F1_PROBELAUF", "1")
    assert geeignete_fahrer(runden, mindestrunden=300) == sorted(runden["driver"].unique())   # Schwelle 60
