from src.aufbereitung import rennmittel_abziehen
from src.modelle import modelle_erzeugen
from src.stage_a import run_stage_a, summarize_stage_a, teammate_pairs
from tests.kuenstliche_daten import kuenstliche_runden


def _l2():
    return {"logreg_l2": modelle_erzeugen()["logreg_l2"]}


def test_teammate_pairs_count():
    assert len(teammate_pairs(kuenstliche_runden())) == 12      # 2 Teams x 6 Rennen


def test_single_driver_team_gives_no_duel():
    df = kuenstliche_runden()
    df = df[~((df["driver"] == "BBB") & (df["race_id"] == "2022-01"))]
    assert all(not (p.race_id == "2022-01" and p.team == "T1") for p in teammate_pairs(df))


def test_stage_a_detects_driver_signal():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    for mode in ("same_race_halves", "loro"):
        s = summarize_stage_a(run_stage_a(df, _l2(), mode), mode)
        assert s.loc["logreg_l2", "mean_acc"] > 0.9, mode


def test_stage_a_chance_without_signal():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0))
    s = summarize_stage_a(run_stage_a(df, _l2(), "loro"), "loro")
    assert 0.35 < s.loc["logreg_l2", "mean_acc"] < 0.65


def test_midseason_team_change_pairs_by_race():
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)})
    last = sorted(df["race_id"].unique())[4]
    pairs = [p for p in teammate_pairs(df) if p.race_id == last]
    assert {p.team for p in pairs} == {"T2"}
    assert {frozenset((p.driver_a, p.driver_b)) for p in pairs} == {
        frozenset(("AAA", "CCC")), frozenset(("AAA", "DDD")), frozenset(("CCC", "DDD"))}


def test_loro_skips_and_counts_pairs_with_too_few_races():
    df = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=4, rennen_je_jahr=2, fahrersignal=2.0))
    table = run_stage_a(df, _l2(), "loro")
    assert len(table) == 8 and table["accuracy"].isna().all()
    assert (table["status"] != "ok").all()
    assert summarize_stage_a(table, "loro").empty


def test_skip_races_are_never_test_races_but_still_train():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    table = run_stage_a(df, _l2(), "loro", skip_races=["2022-01"])
    assert "2022-01" not in set(table["race_id"])
    assert (table["status"] == "ok").all() and len(table) == 10


def test_parallel_gives_same_table():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0))
    a = run_stage_a(df, _l2(), "same_race_halves")
    b = run_stage_a(df, _l2(), "same_race_halves", n_jobs=2)
    assert a.equals(b)


def test_test_races_restricts_duels():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    table = run_stage_a(df, _l2(), "loro", test_races=["2022-01", "2023-02"])
    assert set(table["race_id"]) == {"2022-01", "2023-02"}
    assert (table["status"] == "ok").all()


def test_failing_model_is_recorded_not_raised():
    from sklearn.neighbors import KNeighborsClassifier
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    models = {**_l2(), "knn_big": KNeighborsClassifier(n_neighbors=50)}   # mehr Nachbarn als Trainingsrunden
    table = run_stage_a(df, models, "same_race_halves")
    bad = table[table["model"] == "knn_big"]
    assert bad["accuracy"].isna().all() and bad["status"].str.startswith("Fehler").all()
    assert (table.loc[table["model"] == "logreg_l2", "status"] == "ok").all()
    assert "knn_big" not in summarize_stage_a(table, "same_race_halves").index
