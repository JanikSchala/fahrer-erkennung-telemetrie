import numpy as np
import pandas as pd
import pytest

from src.extract import drs_open_share, lap_features, lap_timing, thin_laps


def _car(n=400, distance_end=5000.0):
    return pd.DataFrame({
        "Distance": np.linspace(0, distance_end, n), "Speed": np.linspace(100, 300, n),
        "Throttle": np.full(n, 100.0), "Brake": np.zeros(n, dtype=bool),
        "nGear": np.resize(np.repeat([3, 4, 3, 4], n // 4), n)})


def test_lap_features_values():
    v = lap_features(_car())
    assert v.shape == (1605,)
    assert v[1600] == pytest.approx(100.0)   # thr_mean
    assert v[1601] == pytest.approx(1.0)     # thr_full
    assert v[1602] == pytest.approx(0.0)     # brk_mean
    assert v[1603] == 3                      # gear_changes
    assert v[1604] == pytest.approx(0.0)     # thr_mod


def test_gear_profile_is_stepwise_not_interpolated():
    gear = lap_features(_car())[1200:1600]
    assert set(np.unique(gear)) == {3.0, 4.0}          # keine Zwischenwerte wie 3,5
    assert gear[0] == 3 and gear[-1] == 4
    assert (np.abs(np.diff(gear)) > 0).sum() == 3      # drei Schaltvorgänge bleiben drei


def test_lap_timing_seconds_and_missing():
    lap = pd.Series({"Sector1Time": pd.Timedelta(seconds=31.285), "Sector2Time": pd.NaT,
                     "Sector3Time": pd.Timedelta(seconds=20.0), "SpeedI1": 230.0, "SpeedI2": np.nan,
                     "SpeedFL": 276.0, "SpeedST": 296.0})
    t = lap_timing(lap)
    assert t[0] == pytest.approx(31.285) and np.isnan(t[1]) and t[2] == pytest.approx(20.0)
    assert t[3] == 230.0 and np.isnan(t[4]) and t[5:] == [276.0, 296.0]


def test_lap_features_none_when_unusable():
    assert lap_features(_car(n=150)) is None
    assert lap_features(_car(distance_end=0.0)) is None
    c = _car()
    c.loc[10, "Speed"] = np.nan
    assert lap_features(c) is None


def test_thin_laps_even_and_keeps_ends():
    df = pd.DataFrame({"lap_number": np.arange(2, 52)})
    out = thin_laps(df, 22)
    assert len(out) == 22 and out["lap_number"].iloc[0] == 2 and out["lap_number"].iloc[-1] == 51
    assert out["lap_number"].is_monotonic_increasing
    assert len(thin_laps(df.head(10), 22)) == 10


def test_drs_open_share_by_distance():
    c = _car()
    c["DRS"] = np.where(np.arange(len(c)) < len(c) // 4, 12, 8)     # erstes Viertel offen, sonst nur "möglich"
    assert drs_open_share(c) == pytest.approx(0.25, abs=0.01)
    c["DRS"] = 1
    assert drs_open_share(c) == 0.0
    assert np.isnan(drs_open_share(c.drop(columns="DRS")))
