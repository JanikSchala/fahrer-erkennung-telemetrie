"""Splits nach Rennen oder Saison; nie zufällig über Runden."""
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def assert_no_leak(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """AssertionError, wenn Training und Test sich Zeilen oder Rennen teilen."""
    assert not set(train_idx) & set(test_idx), "Training und Test überlappen in Zeilen"
    races = df["race_id"].to_numpy()
    shared = set(races[train_idx]) & set(races[test_idx])
    assert not shared, f"Rennen in Training und Test: {sorted(shared)[:5]}"


def leave_one_race_out(df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Je Rennen ein Fold: Test = dieses Rennen, Training = alle anderen (positionelle Indizes)."""
    races = df["race_id"].to_numpy()
    for race in sorted(set(races)):
        test = np.flatnonzero(races == race)
        train = np.flatnonzero(races != race)
        assert_no_leak(df, train, test)
        yield train, test


def group_k_fold(df: pd.DataFrame, n_splits: int = 10) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """k Folds, jedes Rennen liegt vollständig in genau einem Testfold."""
    races = df["race_id"].to_numpy()
    for train, test in GroupKFold(n_splits=n_splits).split(np.zeros(len(df)), groups=races):
        assert_no_leak(df, train, test)
        yield train, test


def season_split(df: pd.DataFrame, train_years: Sequence[int], test_year: int) -> tuple[np.ndarray, np.ndarray]:
    """Training auf train_years, Test auf test_year."""
    years = df["year"].to_numpy()
    train = np.flatnonzero(np.isin(years, list(train_years)))
    test = np.flatnonzero(years == test_year)
    assert_no_leak(df, train, test)
    return train, test
