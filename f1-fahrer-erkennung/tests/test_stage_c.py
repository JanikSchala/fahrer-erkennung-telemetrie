import numpy as np
import pandas as pd

from src.config import feature_columns, normalize_team
from src.dataset import subtract_race_mean
from src.stage_c import find_switchers, run_stage_c
from tests.synthetic import make_synthetic


def test_find_switchers_real_switch():
    sw = find_switchers(make_synthetic(n_races=6, switch={"AAA": ("T2", 3)}), min_laps=10)
    assert sw["driver"].tolist() == ["AAA"] and sw.loc[0, "new_team"] == "T2"
    assert sw.loc[0, "old_team"] == "T1" and sw.loc[0, "first_new_race"] == "2023-01"
    assert sw.loc[0, "n_laps_old"] == 60 and sw.loc[0, "n_laps_new"] == 60


def test_find_switchers_ignores_return_to_old_team():
    # wie Lawson 2025: Racing Bulls -> Red Bull (kurz) -> zurück zu Racing Bulls
    df = make_synthetic(n_races=6, switch={"AAA": ("T2", 2)})
    df.loc[(df["driver"] == "AAA") & (df["race_id"] >= df["race_id"].unique()[4]), "team"] = "T1"
    sw = find_switchers(df, min_laps=10)
    assert (sw["new_team"] == "T1").sum() == 0       # Rückkehr ins alte Team ist kein Wechsel
    assert sw["new_team"].tolist() == ["T2"]


def test_find_switchers_needs_min_laps_on_both_sides():
    df = make_synthetic(n_races=6, switch={"AAA": ("T2", 5)})   # nur ein Rennen (20 Runden) im neuen Team
    assert find_switchers(df, min_laps=30).empty
    assert len(find_switchers(df, min_laps=20)) == 1


def test_find_switchers_ignores_rebrand():
    df = make_synthetic(n_races=6); m = df["driver"] == "AAA"
    df.loc[m, "team"] = np.where(df.loc[m, "year"] == 2022, "Alfa Romeo", "Kick Sauber")
    df["team"] = df["team"].map(normalize_team)
    assert find_switchers(df, min_laps=10).empty


def test_stage_c_driver_signal_follows_driver():
    df = subtract_race_mean(make_synthetic(driver_signal=3.0, switch={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    assert r.loc[0, "share_as_driver"] > 0.8
    assert r.loc[0, "n_new_laps"] == 60 and r.loc[0, "chance"] == 0.25


def test_stage_c_team_signal_follows_car():
    df = subtract_race_mean(make_synthetic(driver_signal=0.0, team_signal=3.0, switch={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    assert r.loc[0, "share_as_new_team_driver"] > 0.8 and r.loc[0, "share_as_driver"] < 0.3


def test_stage_c_shares_sum_to_one_and_old_mate_counted():
    # Runden des Wechslers im neuen Team sehen aus wie die des alten Teamkollegen
    df = subtract_race_mean(make_synthetic(driver_signal=3.0, switch={"AAA": ("T2", 3)}))
    cols = feature_columns()
    bbb = df.loc[df["driver"] == "BBB", cols].mean().to_numpy()
    new_aaa = (df["driver"] == "AAA") & (df["team"] == "T2")
    df.loc[new_aaa, cols] = bbb + np.random.default_rng(1).normal(scale=0.3, size=(new_aaa.sum(), len(cols)))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    shares = r.loc[0, ["share_as_driver", "share_as_new_team_driver", "share_as_old_team_mate", "share_other"]]
    assert abs(shares.sum() - 1) < 1e-9 and r.loc[0, "share_as_old_team_mate"] > 0.8


def test_stage_c_skip_races_removes_test_laps():
    df = subtract_race_mean(make_synthetic(driver_signal=3.0, switch={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10, skip_races=["2023-01"])
    assert r.loc[0, "n_new_laps"] == 40


def test_stage_c_parallel_matches_sequential():
    df = subtract_race_mean(make_synthetic(driver_signal=1.0, switch={"AAA": ("T2", 3), "CCC": ("T1", 4)}))
    seq = run_stage_c(df, "logreg_l2", min_laps=10, n_jobs=1)
    par = run_stage_c(df, "logreg_l2", min_laps=10, n_jobs=2)
    assert len(seq) == 2
    pd.testing.assert_frame_equal(seq, par)


def test_stage_c_pred_counts_cover_all_test_laps():
    df = subtract_race_mean(make_synthetic(driver_signal=3.0, switch={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    counts = dict(item.split(":") for item in r.loc[0, "pred_counts"].split())
    assert sum(int(v) for v in counts.values()) == r.loc[0, "n_new_laps"]
    assert int(counts["AAA"]) / r.loc[0, "n_new_laps"] == r.loc[0, "share_as_driver"]
