import numpy as np
import pandas as pd
import pytest

from src.extraktion import (anteil_drs_offen, rundenmerkmale, runden_gleichmaessig_ausduennen,
                            sektorzeiten_und_speedtraps)


def _autodaten(messpunkte=400, streckenende=5000.0):
    return pd.DataFrame({
        "Distance": np.linspace(0, streckenende, messpunkte), "Speed": np.linspace(100, 300, messpunkte),
        "Throttle": np.full(messpunkte, 100.0), "Brake": np.zeros(messpunkte, dtype=bool),
        "nGear": np.resize(np.repeat([3, 4, 3, 4], messpunkte // 4), messpunkte)})


def test_rundenmerkmale_liefern_die_erwarteten_kennzahlen():
    merkmale = rundenmerkmale(_autodaten())
    assert merkmale.shape == (1605,)
    assert merkmale[1600] == pytest.approx(100.0)   # thr_mean
    assert merkmale[1601] == pytest.approx(1.0)     # thr_full
    assert merkmale[1602] == pytest.approx(0.0)     # brk_mean
    assert merkmale[1603] == 3                      # gear_changes
    assert merkmale[1604] == pytest.approx(0.0)     # thr_mod


def test_gang_bleibt_eine_stufe_und_wird_nicht_gemittelt():
    gang = rundenmerkmale(_autodaten())[1200:1600]
    assert set(np.unique(gang)) == {3.0, 4.0}          # keine Zwischenwerte wie 3,5
    assert gang[0] == 3 and gang[-1] == 4
    assert (np.abs(np.diff(gang)) > 0).sum() == 3      # drei Schaltvorgänge bleiben drei


def test_sektorzeiten_in_sekunden_und_fehlende_werte_als_nan():
    runde = pd.Series({"Sector1Time": pd.Timedelta(seconds=31.285), "Sector2Time": pd.NaT,
                       "Sector3Time": pd.Timedelta(seconds=20.0), "SpeedI1": 230.0, "SpeedI2": np.nan,
                       "SpeedFL": 276.0, "SpeedST": 296.0})
    werte = sektorzeiten_und_speedtraps(runde)
    assert werte[0] == pytest.approx(31.285) and np.isnan(werte[1]) and werte[2] == pytest.approx(20.0)
    assert werte[3] == 230.0 and np.isnan(werte[4]) and werte[5:] == [276.0, 296.0]


def test_unbrauchbare_runden_liefern_keine_merkmale():
    assert rundenmerkmale(_autodaten(messpunkte=150)) is None
    assert rundenmerkmale(_autodaten(streckenende=0.0)) is None
    autodaten = _autodaten()
    autodaten.loc[10, "Speed"] = np.nan
    assert rundenmerkmale(autodaten) is None


def test_ausduennen_verteilt_gleichmaessig_und_behaelt_erste_und_letzte_runde():
    runden = pd.DataFrame({"lap_number": np.arange(2, 52)})
    ausgeduennt = runden_gleichmaessig_ausduennen(runden, 22)
    assert len(ausgeduennt) == 22
    assert ausgeduennt["lap_number"].iloc[0] == 2 and ausgeduennt["lap_number"].iloc[-1] == 51
    assert ausgeduennt["lap_number"].is_monotonic_increasing
    assert len(runden_gleichmaessig_ausduennen(runden.head(10), 22)) == 10


def test_drs_anteil_wird_ueber_die_strecke_gemessen():
    autodaten = _autodaten()
    # erstes Viertel offen, sonst nur "möglich"
    autodaten["DRS"] = np.where(np.arange(len(autodaten)) < len(autodaten) // 4, 12, 8)
    assert anteil_drs_offen(autodaten) == pytest.approx(0.25, abs=0.01)
    autodaten["DRS"] = 1
    assert anteil_drs_offen(autodaten) == 0.0
    assert np.isnan(anteil_drs_offen(autodaten.drop(columns="DRS")))
