import numpy as np

from src.dataset import feature_matrix
from src.models import make_models
from src.splits import assert_no_leak
from src.tuning import EXTENSIONS, GRIDS, evaluation_splits, pick_tuning_races, tune, tuning_splits
from tests.synthetic import make_synthetic


def test_pick_tuning_races_is_stratified_and_deterministic():
    df = make_synthetic(n_races=8, races_per_year=4)
    a = pick_tuning_races(df, per_year=2, seed=1)
    assert a == pick_tuning_races(df, per_year=2, seed=1)
    assert len(a) == 4 and len(set(a)) == 4
    assert sorted(int(r[:4]) for r in a) == [2022, 2022, 2023, 2023]


def test_pick_tuning_races_takes_all_if_year_has_fewer():
    df = make_synthetic(n_races=4, races_per_year=2)
    assert len(pick_tuning_races(df, per_year=5)) == 4


def test_tuning_and_evaluation_races_never_overlap_as_test():
    df = make_synthetic(n_races=8, races_per_year=4)
    tune_races = pick_tuning_races(df, per_year=1)
    races = df["race_id"].to_numpy()
    tune_test = set().union(*[set(races[te]) for _, te in tuning_splits(df, tune_races)])
    eval_test = set().union(*[set(races[te]) for _, te in evaluation_splits(df, tune_races)])
    assert tune_test == set(tune_races)
    assert not tune_test & eval_test
    assert tune_test | eval_test == set(races)
    for tr, te in list(tuning_splits(df, tune_races)) + list(evaluation_splits(df, tune_races)):
        assert_no_leak(df, tr, te)


def test_grids_only_name_existing_parameters():
    models = make_models()
    assert set(GRIDS) == set(models) and set(EXTENSIONS) <= set(models)
    for name, grid in list(GRIDS.items()) + list(EXTENSIONS.items()):
        valid = models[name].get_params()
        for g in (grid if isinstance(grid, list) else [grid]):
            assert g and all(k in valid for k in g), (name, [k for k in g if k not in valid])


def test_tune_returns_sorted_table_with_best_first():
    df = make_synthetic(driver_signal=2.0)
    X, y = feature_matrix(df), df["driver"].to_numpy()
    races = pick_tuning_races(df, per_year=1)
    grid = {"knn": {"kneighborsclassifier__n_neighbors": [3, 15]}}
    table = tune("knn", X, y, df, races, grid=grid["knn"])
    assert len(table) == 2
    assert table["accuracy"].is_monotonic_decreasing
    assert {"kneighborsclassifier__n_neighbors", "accuracy", "top3", "seconds"} <= set(table.columns)
    assert table["accuracy"].iloc[0] > 0.9
