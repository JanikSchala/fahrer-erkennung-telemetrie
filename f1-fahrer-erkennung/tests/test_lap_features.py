import numpy as np
import pandas as pd
import pytest

from src.extract import lap_features, thin_laps


def _car(n=400, distance_end=5000.0):
    return pd.DataFrame({
        "Distance": np.linspace(0, distance_end, n), "Speed": np.linspace(100, 300, n),
        "Throttle": np.full(n, 100.0), "Brake": np.zeros(n, dtype=bool),
        "nGear": np.resize(np.repeat([3, 4, 3, 4], n // 4), n)})


def test_lap_features_values():
    v = lap_features(_car())
    assert v.shape == (305,)
    assert v[300] == pytest.approx(100.0)   # thr_mean
    assert v[301] == pytest.approx(1.0)     # thr_full
    assert v[302] == pytest.approx(0.0)     # brk_mean
    assert v[303] == 3                      # gear_changes
    assert v[304] == pytest.approx(0.0)     # thr_mod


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
