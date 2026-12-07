import numpy as np
import pytest

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.modelle import modelle_erzeugen
from src.stage_b import results_table, run_stage_b, stage_b_splits
from src.aufteilung import pruefe_keine_ueberschneidung
from tests.kuenstliche_daten import kuenstliche_runden


def _lda():
    return {"lda": modelle_erzeugen()["lda"]}


def test_stage_b_signal_and_team_effect():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    r = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    assert r.accuracy > 0.9 and r.chance == pytest.approx(0.25) and r.n_classes == 4
    only_team = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0))
    r2 = run_stage_b(only_team, _lda(), "loro", min_laps=10)["lda"]
    assert r2.team_accuracy > 0.9 and r2.accuracy < 0.7          # erkennt Auto, nicht Fahrer


def test_nuisance_control_stays_near_chance():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    r = run_stage_b(df, {"forest": modelle_erzeugen()["forest"]}, "loro", use="nuisance", min_laps=10)["forest"]
    assert r.accuracy < 0.4


def test_season_split_chance_uses_test_classes():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)          # 2022 bis 2025
    df = df[~((df["driver"] == "DDD") & (df["year"] == 2025))]
    r = run_stage_b(rennmittel_abziehen(df), _lda(), "season", min_laps=10)["lda"]
    assert r.n_classes == 4 and r.chance == pytest.approx(1 / 3)


def test_skip_races_are_never_tested_in_any_split():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    skip = ["2022-01", "2025-02"]
    races = df["race_id"].to_numpy()
    for split in ("loro", "group10", "season"):
        folds = list(stage_b_splits(df, split, skip_races=skip))
        tested = set().union(*[set(races[te]) for _, te in folds])
        assert not tested & set(skip), split
        for tr, te in folds:
            pruefe_keine_ueberschneidung(df, tr, te)
    loro = list(stage_b_splits(df, "loro", skip_races=skip))
    assert len(loro) == 6 and all(np.isin(np.flatnonzero(races == "2022-01"), tr).all() for tr, _ in loro)


def test_predictions_and_table():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    res = run_stage_b(df, _lda(), "loro", min_laps=10)
    pred = res["lda"].predictions
    assert {"race_id", "year", "team", "driver", "pred", "in_top3"} <= set(pred.columns)
    assert len(pred) == len(df) and pred["in_top3"].mean() >= (pred["pred"] == pred["driver"]).mean()
    assert res["lda"].confusion.shape == (4, 4)
    t = results_table(res)
    assert list(t["model"]) == ["lda"] and "confusion" not in t.columns and "predictions" not in t.columns


def test_feature_matrix_channels():
    df = kuenstliche_runden()
    assert merkmalsmatrix(df).shape[1] == 1605
    assert merkmalsmatrix(df, kanaele=("speed",)).shape[1] == 400
    assert merkmalsmatrix(df, kanaele=("speed", "gear")).shape[1] == 800


def test_team_accuracy_uses_team_of_that_race_for_switchers():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)}, fahrersignal=0.0, teamsignal=3.0))
    r = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    assert r.team_accuracy > 0.85


def test_parallel_folds_same_result():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0))
    a = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    b = run_stage_b(df, _lda(), "loro", min_laps=10, n_jobs=2)["lda"]
    assert a.accuracy == b.accuracy and a.predictions.equals(b.predictions)


def test_balanced_accuracy_is_mean_recall_per_driver():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.3))
    r = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    p = r.predictions
    expected = (p["pred"] == p["driver"]).groupby(p["driver"]).mean().mean()
    assert r.balanced_accuracy == pytest.approx(expected)
    assert "balanced_accuracy" in results_table({"lda": r}).columns


def test_team_relative_removes_car_but_keeps_driver():
    from src.aufbereitung import teammittel_abziehen
    car_only = teammittel_abziehen(rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0)))
    r = run_stage_b(car_only, _lda(), "loro", min_laps=10)["lda"]
    assert r.accuracy < 0.4                                   # ohne Fahrersignal bleibt nur Raten
    driver = teammittel_abziehen(rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0, teamsignal=3.0)))
    assert run_stage_b(driver, _lda(), "loro", min_laps=10)["lda"].accuracy > 0.9


def test_within_team_picks_only_teammates():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    r = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    pred = r.predictions
    mates = df.groupby(["race_id", "team"])["driver"].agg(set)
    assert all(p in mates[(race, t)] for race, t, p in zip(pred["race_id"], pred["team"], pred["pred_in_team"]))
    assert r.within_team_accuracy == pytest.approx((pred["pred_in_team"] == pred["driver"]).mean())
    assert r.within_team_accuracy > 0.9


def test_within_team_is_coin_flip_without_driver_signal():
    only_team = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0))
    r = run_stage_b(only_team, _lda(), "loro", min_laps=10)["lda"]
    assert 0.3 < r.within_team_accuracy < 0.7 and r.team_accuracy > 0.9
    assert "within_team_accuracy" in results_table({"lda": r}).columns


def test_within_team_counts_only_teams_with_two_drivers():
    # Review: mit nur einem Fahrer des Teams im Rennen ist pred_in_team trivial richtig und zählt nicht
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4, fahrersignal=0.0, teamsignal=3.0))
    df = df[~((df["driver"] == "BBB") & df["race_id"].isin(["2022-01", "2022-02", "2023-01", "2023-02"]))]
    r = run_stage_b(df, _lda(), "loro", min_laps=10)["lda"]
    p = r.predictions
    two = p.groupby(["race_id", "team"])["driver"].transform("nunique") >= 2
    assert r.within_team_accuracy == pytest.approx((p.loc[two, "pred_in_team"] == p.loc[two, "driver"]).mean())
