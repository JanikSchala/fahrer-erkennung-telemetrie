import numpy as np
import pytest

from src.config import feature_columns
from src.dataset import (dataset_report, eligible_drivers, load_features, nuisance_matrix,
                         subtract_race_mean)
from tests.synthetic import make_synthetic


def test_subtract_race_mean_zero_per_race():
    df = subtract_race_mean(make_synthetic())
    assert df.groupby("race_id")[feature_columns()].mean().abs().to_numpy().max() < 1e-9


def test_eligible_drivers_needs_laps_and_seasons():
    df = make_synthetic()                       # 20 Runden x 6 Rennen = 120 je Fahrer, 2 Saisons
    assert eligible_drivers(df, min_laps=100, min_seasons=2) == ["AAA", "BBB", "CCC", "DDD"]
    assert eligible_drivers(df, min_laps=500) == []
    assert eligible_drivers(df[df["year"] == 2022], min_laps=1, min_seasons=2) == []


def test_nuisance_matrix_rows_and_no_nan():
    df = make_synthetic()
    df.loc[0, "compound"] = None
    df.loc[1, "tyre_life"] = np.nan
    m = nuisance_matrix(df)
    assert m.shape[0] == len(df) and not np.isnan(m).any()


def test_dataset_report_lists_drivers_below_minimum():
    rep = dataset_report(make_synthetic(laps_per_driver=5), min_laps=300)
    assert set(rep["drivers_below_min"]["driver"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert list(rep["laps_per_driver"].columns[:4]) == ["driver", "laps", "seasons", "races"]


def test_load_features_normalizes_team_and_keeps_raw(tmp_path):
    df = make_synthetic(n_races=1, races_per_year=1)
    df["team"] = np.where(df["team"] == "T1", "AlphaTauri", "RB")
    df.drop(columns="team_raw").to_parquet(tmp_path / "2022_01.parquet")
    out = load_features(tmp_path)
    assert set(out["team"]) == {"Racing Bulls"} and set(out["team_raw"]) == {"AlphaTauri", "RB"}
    assert list(out.index) == list(range(len(out)))


def _with_throttle(df, plateau_by_driver):
    """Gas-Profil: halbe Runde Vollgas auf dem Niveau des Fahrers, sonst 40 %."""
    df = df.copy()
    thr = [f"throttle_{i:03d}" for i in range(100)]
    for drv, level in plateau_by_driver.items():
        m = df["driver"] == drv
        prof = np.where(np.arange(100) < 50, level, 40.0)
        df.loc[m, thr] = np.tile(prof, (m.sum(), 1))
    return df


def test_normalize_throttle_removes_sensor_calibration():
    from src.dataset import normalize_throttle
    df = _with_throttle(make_synthetic(), {"AAA": 98.0, "BBB": 100.0, "CCC": 99.0, "DDD": 100.0})
    out = normalize_throttle(df)
    thr = [f"throttle_{i:03d}" for i in range(100)]
    for drv in ("AAA", "BBB", "CCC"):
        assert out.loc[out["driver"] == drv, thr].to_numpy().max() == pytest.approx(100.0)
    a = out[out["driver"] == "AAA"].iloc[0]; b = out[out["driver"] == "BBB"].iloc[0]
    assert a["thr_full"] == pytest.approx(b["thr_full"]) == pytest.approx(0.5)
    assert a["thr_mean"] == pytest.approx(b["thr_mean"], abs=1.0)
    assert out[thr].to_numpy().max() <= 100.0


def test_drop_broken_laps():
    from src.dataset import drop_broken_laps
    df = make_synthetic()
    df["brk_mean"], df["gear_changes"] = 0.15, 40.0          # normale Runden
    df.loc[[3, 7], "brk_mean"] = 1.0
    df.loc[11, "gear_changes"] = 0
    assert len(drop_broken_laps(df)) == len(df) - 3


def test_nuisance_matrix_treats_string_none_as_unknown():
    df = make_synthetic()
    df["compound"] = "SOFT"
    df.loc[0, "compound"] = None
    df.loc[1, "compound"] = "None"              # so steht es in den echten Parquet-Dateien
    m = nuisance_matrix(df)
    assert m.shape[1] == 2 + 2                  # SOFT, UNKNOWN + Reifenalter, Rundennummer
    assert m[0, 1] == 1.0 and m[1, 1] == 1.0
