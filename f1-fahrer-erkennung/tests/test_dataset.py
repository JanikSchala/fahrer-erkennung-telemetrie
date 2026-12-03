import numpy as np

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
