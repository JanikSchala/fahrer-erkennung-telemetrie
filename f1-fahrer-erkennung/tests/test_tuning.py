import numpy as np

from src.aufbereitung import merkmalsmatrix
from src.modelle import modelle_erzeugen
from src.aufteilung import pruefe_keine_ueberschneidung
from src.tuning import EXTENSIONS, GRIDS, evaluation_splits, pick_tuning_races, tune, tuning_splits
from tests.kuenstliche_daten import kuenstliche_runden


def test_pick_tuning_races_is_stratified_and_deterministic():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4)
    a = pick_tuning_races(df, per_year=2, seed=1)
    assert a == pick_tuning_races(df, per_year=2, seed=1)
    assert len(a) == 4 and len(set(a)) == 4
    assert sorted(int(r[:4]) for r in a) == [2022, 2022, 2023, 2023]


def test_pick_tuning_races_takes_all_if_year_has_fewer():
    df = kuenstliche_runden(anzahl_rennen=4, rennen_je_jahr=2)
    assert len(pick_tuning_races(df, per_year=5)) == 4


def test_tuning_and_evaluation_races_never_overlap_as_test():
    df = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4)
    tune_races = pick_tuning_races(df, per_year=1)
    races = df["race_id"].to_numpy()
    tune_test = set().union(*[set(races[te]) for _, te in tuning_splits(df, tune_races)])
    eval_test = set().union(*[set(races[te]) for _, te in evaluation_splits(df, tune_races)])
    assert tune_test == set(tune_races)
    assert not tune_test & eval_test
    assert tune_test | eval_test == set(races)
    for tr, te in list(tuning_splits(df, tune_races)) + list(evaluation_splits(df, tune_races)):
        pruefe_keine_ueberschneidung(df, tr, te)


def test_grids_only_name_existing_parameters():
    models = modelle_erzeugen()
    assert set(GRIDS) == set(models) and set(EXTENSIONS) <= set(models)
    for name, grid in list(GRIDS.items()) + list(EXTENSIONS.items()):
        valid = models[name].get_params()
        for g in (grid if isinstance(grid, list) else [grid]):
            assert g and all(k in valid for k in g), (name, [k for k in g if k not in valid])


def test_tune_returns_sorted_table_with_best_first():
    df = kuenstliche_runden(fahrersignal=2.0)
    X, y = merkmalsmatrix(df), df["driver"].to_numpy()
    races = pick_tuning_races(df, per_year=1)
    grid = {"knn": {"kneighborsclassifier__n_neighbors": [3, 15]}}
    table = tune("knn", X, y, df, races, grid=grid["knn"])
    assert len(table) == 2
    assert table["accuracy"].is_monotonic_decreasing
    assert {"kneighborsclassifier__n_neighbors", "accuracy", "top3", "seconds"} <= set(table.columns)
    assert table["accuracy"].iloc[0] > 0.9


def test_best_settings_combines_grids_and_skips_k1(tmp_path):
    import pandas as pd
    from src.tuning import best_settings
    pd.DataFrame({"kneighborsclassifier__n_neighbors": [15, 5], "accuracy": [0.30, 0.38],
                  "top3": [0.6, 0.59], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_knn.csv", index=False)
    pd.DataFrame({"kneighborsclassifier__n_neighbors": [1], "accuracy": [0.39],
                  "top3": [0.43], "seconds": [1]}).to_csv(tmp_path / "tuning_knn_ext.csv", index=False)
    assert best_settings("knn", tmp_path) == {"kneighborsclassifier__n_neighbors": 5}
    pd.DataFrame({"max_features": ["sqrt", "0.05"], "min_samples_leaf": [1, 3], "accuracy": [0.4, 0.5],
                  "top3": [0, 0], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_forest.csv", index=False)
    assert best_settings("forest", tmp_path) == {"max_features": 0.05, "min_samples_leaf": 3}


def test_models_use_best_tuning_settings():
    import pytest
    from src.konstanten import ERGEBNISORDNER
    from src.tuning import best_settings
    models = modelle_erzeugen()
    for name in GRIDS:
        if not (ERGEBNISORDNER / f"tuning_{name}.csv").exists():
            pytest.skip("keine Tuning-Ergebnisse")
        params = models[name].get_params()
        for key, value in best_settings(name).items():
            assert params[key] == value, (name, key, params[key], value)


def test_tune_stage_a_scores_only_tuning_races():
    from src.aufbereitung import rennmittel_abziehen
    from src.tuning import STAGE_A_GRIDS, tune_stage_a
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    grid = {"kneighborsclassifier__n_neighbors": [3, 5]}
    table = tune_stage_a("knn", df, ["2022-01", "2023-01"], "same_race_halves", grid=grid)
    assert len(table) == 2 and table["mean_acc"].is_monotonic_decreasing
    assert {"kneighborsclassifier__n_neighbors", "mean_acc", "mean_auc", "n_duels", "seconds"} <= set(table.columns)
    assert (table["n_duels"] == 4).all()                     # 2 Rennen x 2 Teams
    models = modelle_erzeugen()
    for name, g in STAGE_A_GRIDS.items():
        for gg in (g if isinstance(g, list) else [g]):
            assert all(k in models[name].get_params() for k in gg), name


def test_tuned_models_apply_settings_from_prefix(tmp_path):
    import pandas as pd
    from src.tuning import best_settings, tuned_models
    pd.DataFrame({"max_depth": [4, 8], "min_samples_leaf": [3, 1], "mean_acc": [0.7, 0.6], "mean_auc": [0, 0],
                  "n_duels": [1, 1], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_stage_a_loro_tree.csv", index=False)
    assert best_settings("tree", tmp_path, prefix="tuning_stage_a_loro_", score="mean_acc") == {
        "max_depth": 4, "min_samples_leaf": 3}
    models = tuned_models("tuning_stage_a_loro_", tmp_path, score="mean_acc")
    assert models["tree"].get_params()["max_depth"] == 4
    def flat(m):
        return {k: v for k, v in m.get_params().items() if "__" in k}
    assert flat(models["lda"]) == flat(modelle_erzeugen()["lda"])              # ohne Datei: Standard


def test_stage_a_grid_for_halves_keeps_knn_small():
    from src.tuning import stage_a_grid
    ks = stage_a_grid("knn", "same_race_halves")["kneighborsclassifier__n_neighbors"]
    assert max(ks) <= 7                                       # 8 Trainingsrunden sind das Minimum
    assert stage_a_grid("lda", "loro") == stage_a_grid("lda", "same_race_halves")


def test_stage_a_extensions_name_existing_parameters():
    from src.tuning import STAGE_A_EXTENSIONS
    models = modelle_erzeugen()
    for mode, grids in STAGE_A_EXTENSIONS.items():
        for name, grid in grids.items():
            for g in (grid if isinstance(grid, list) else [grid]):
                assert all(k in models[name].get_params() for k in g), (mode, name)


def test_nuisance_grids_name_existing_parameters():
    from src.tuning import NUISANCE_GRIDS
    models = modelle_erzeugen()
    assert set(NUISANCE_GRIDS) == {"forest", "logreg_l2"}
    for name, g in NUISANCE_GRIDS.items():
        assert all(k in models[name].get_params() for k in g), name
