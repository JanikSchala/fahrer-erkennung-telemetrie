import numpy as np
import pandas as pd
import pytest

from src.aufbereitung import merkmalsmatrix
from src.evaluate import (chance_level, evaluate_splits, majority_baseline, team_accuracy,
                          top_k_accuracy)
from src.modelle import modelle_erzeugen
from src.aufteilung import je_rennen_ein_test
from tests.kuenstliche_daten import kuenstliche_runden


def test_top_k_team_accuracy_and_chance():
    proba = np.array([[.6, .3, .1], [.2, .3, .5]]); classes = np.array(["A", "B", "C"])
    assert top_k_accuracy(proba, classes, np.array(["B", "A"]), k=1) == 0.0
    assert top_k_accuracy(proba, classes, np.array(["B", "A"]), k=2) == 0.5
    assert team_accuracy(np.array(["A", "B"]), np.array(["B", "B"]), {"A": "T", "B": "T"}) == 1.0
    assert chance_level(np.array(["A", "A", "B"])) == 0.5


def test_majority_baseline_uses_training_majority():
    assert majority_baseline(np.array(["A", "A", "B"]), np.array(["A", "B", "B", "B"])) == 0.25


def test_evaluate_splits_skips_unseen_class():
    df = kuenstliche_runden(fahrersignal=2.0)
    extra = df[df["driver"] == "DDD"].copy(); extra["driver"] = "EEE"
    extra = extra[extra["race_id"] == extra["race_id"].iloc[0]]          # EEE fährt nur ein Rennen
    both = pd.concat([df, extra], ignore_index=True)
    res = evaluate_splits(modelle_erzeugen()["lda"], merkmalsmatrix(both), both["driver"].to_numpy(),
                          je_rennen_ein_test(both))
    assert res.n_skipped == len(extra) and res.accuracy > 0.8
    assert len(res.y_true) == len(both) - len(extra)
    assert (np.diff(res.test_index) > 0).all()                            # sortiert nach Zeile
    assert res.proba.shape == (len(res.y_true), len(res.classes))
    assert np.allclose(res.proba.sum(axis=1), 1.0)


def test_signal_vs_no_signal():
    for signal, ok in ((2.0, lambda a: a > 0.9), (0.0, lambda a: a < 0.4)):
        df = kuenstliche_runden(fahrersignal=signal)
        res = evaluate_splits(modelle_erzeugen()["logreg_l2"], merkmalsmatrix(df),
                              df["driver"].to_numpy(), je_rennen_ein_test(df))
        assert ok(res.accuracy), (signal, res.accuracy)
        assert res.top3 >= res.accuracy


def test_parallel_folds_give_same_result():
    df = kuenstliche_runden(fahrersignal=2.0)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    seq = evaluate_splits(modelle_erzeugen()["lda"], X, y, je_rennen_ein_test(df))
    par = evaluate_splits(modelle_erzeugen()["lda"], X, y, je_rennen_ein_test(df), n_jobs=2)
    assert np.array_equal(seq.test_index, par.test_index)
    assert np.array_equal(seq.y_pred, par.y_pred)
    assert np.allclose(seq.proba, par.proba)
    assert seq.n_skipped == par.n_skipped
