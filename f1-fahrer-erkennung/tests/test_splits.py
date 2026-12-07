import numpy as np
import pytest

from src.splits import assert_no_leak, group_k_fold, leave_one_race_out, season_split
from tests.kuenstliche_daten import kuenstliche_runden


def test_loro_disjoint_races_and_covers_all():
    df = kuenstliche_runden()
    seen = []
    for tr, te in leave_one_race_out(df):
        assert not set(df.iloc[tr]["race_id"]) & set(df.iloc[te]["race_id"])
        seen += list(te)
    assert sorted(seen) == list(range(len(df)))


def test_group_k_fold_keeps_races_together():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    folds = list(group_k_fold(df, n_splits=4))
    assert len(folds) == 4
    for tr, te in folds:
        assert not set(df.iloc[tr]["race_id"]) & set(df.iloc[te]["race_id"])


def test_season_split_years():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    tr, te = season_split(df, [2022, 2023], 2024)
    assert set(df.iloc[tr]["year"]) == {2022, 2023} and set(df.iloc[te]["year"]) == {2024}


def test_assert_no_leak_catches_overlap():
    df = kuenstliche_runden()
    with pytest.raises(AssertionError):
        assert_no_leak(df, np.array([0, 1, 2]), np.array([2, 3]))
    with pytest.raises(AssertionError):                        # gleiches Rennen, andere Zeilen
        assert_no_leak(df, np.array([0]), np.array([1]))


def test_splits_work_on_non_default_index():
    df = kuenstliche_runden().iloc[::2]                              # Index mit Lücken
    for tr, te in leave_one_race_out(df):
        assert te.max() < len(df)
