import numpy as np
import pytest

from src.konstanten import KANAELE, KENNZAHLEN, merkmalsspalten
from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.interpret import importance_by_section, learning_curve_by_seasons, lda_projection, variance_by_level
from tests.kuenstliche_daten import kuenstliche_runden


def test_learning_curve_rows_and_fixed_classes():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0))
    lc = learning_curve_by_seasons(df, "lda", test_year=2025, min_laps=10)
    assert lc["n_train_seasons"].tolist() == [1, 2, 3] and (lc["test_accuracy"] > 0.8).all()
    assert lc["train_years"].tolist() == ["2024", "2023-2024", "2022-2024"]
    assert (lc["chance"] == 0.25).all() and (lc["n_classes"] == 4).all()


def test_learning_curve_classes_need_test_year_and_latest_season():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0)
    df = df[~((df["driver"] == "DDD") & (df["year"] == 2024))]          # DDD fehlt in der jüngsten Trainingssaison
    lc = learning_curve_by_seasons(rennmittel_abziehen(df), "lda", test_year=2025, min_laps=10)
    assert (lc["n_classes"] == 3).all() and np.allclose(lc["chance"], 1 / 3)


def test_learning_curve_skips_races_in_test():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2, fahrersignal=2.0))
    full = learning_curve_by_seasons(df, "lda", test_year=2025, min_laps=10)
    part = learning_curve_by_seasons(df, "lda", test_year=2025, min_laps=10, skip_races=["2025-01"])
    assert (part["n_test"] == full["n_test"] / 2).all()


def test_importance_by_section_keeps_total():
    imp = np.random.default_rng(0).random(1605); imp /= imp.sum()
    out = importance_by_section(imp)
    assert len(out) == 1605 and out["importance"].sum() == pytest.approx(1.0)
    assert out["channel"].nunique() == 9 and out["position"].isna().sum() == 5


def test_importance_by_section_order_and_positions():
    imp = np.arange(len(merkmalsspalten()), dtype=float)
    out = importance_by_section(imp)
    assert out["channel"].iloc[0] == KANAELE[0] and out["channel"].iloc[-1] == KENNZAHLEN[-1]
    gear = out[out["channel"] == "gear"]
    assert gear["position"].min() == 0.0 and gear["position"].max() == 1.0
    assert out.loc[out["channel"] == "brake", "importance"].iloc[0] == 800       # Reihenfolge wie merkmalsspalten()


def test_lda_projection_shapes():
    df = kuenstliche_runden(fahrersignal=2.0)
    Z, ev = lda_projection(merkmalsmatrix(df), df["driver"].to_numpy())
    assert Z.shape == (len(df), 2) and ev.shape == (2,)


def test_variance_by_level_car_signal_is_team_level():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, fahrer_je_team={"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD"),
                                                                       "T3": ("EEE", "FFF")},
                                           fahrersignal=0.0, teamsignal=3.0))
    v = variance_by_level(df, merkmalsspalten()[:50] + ["thr_mean"]).set_index("feature")
    assert np.allclose(v[["team", "driver", "lap"]].sum(axis=1), 1.0)
    assert v["team"].mean() > 0.7 and (v["driver"] < 0.05).all()


def test_variance_by_level_driver_signal_is_driver_level():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, fahrer_je_team={"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD"),
                                                                       "T3": ("EEE", "FFF")},
                                           fahrersignal=3.0, teamsignal=0.0))
    v = variance_by_level(df, merkmalsspalten()[:50]).set_index("feature")
    assert v["driver"].mean() > 0.3 and v["lap"].mean() < 0.3
