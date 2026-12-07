import numpy as np
import pandas as pd

from src.konstanten import merkmalsspalten, einheitlicher_teamname
from src.aufbereitung import rennmittel_abziehen
from src.stage_c import _switch_folds, find_switchers, moved_team, run_stage_c
from tests.kuenstliche_daten import kuenstliche_runden


def test_find_switchers_real_switch():
    sw = find_switchers(kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)}), min_laps=10)
    assert sw["driver"].tolist() == ["AAA"] and sw.loc[0, "new_team"] == "T2"
    assert sw.loc[0, "old_team"] == "T1" and sw.loc[0, "first_new_race"] == "2023-01"
    assert sw.loc[0, "n_laps_old"] == 60 and sw.loc[0, "n_laps_new"] == 60


def test_find_switchers_ignores_return_to_old_team():
    # wie Lawson 2025: Racing Bulls -> Red Bull (kurz) -> zurück zu Racing Bulls
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})
    df.loc[(df["driver"] == "AAA") & (df["race_id"] >= df["race_id"].unique()[4]), "team"] = "T1"
    sw = find_switchers(df, min_laps=10)
    assert (sw["new_team"] == "T1").sum() == 0       # Rückkehr ins alte Team ist kein Wechsel
    assert sw["new_team"].tolist() == ["T2"]


def test_find_switchers_needs_min_laps_on_both_sides():
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 5)})   # nur ein Rennen (20 Runden) im neuen Team
    assert find_switchers(df, min_laps=30).empty
    assert len(find_switchers(df, min_laps=20)) == 1


def test_find_switchers_ignores_rebrand():
    df = kuenstliche_runden(anzahl_rennen=6); m = df["driver"] == "AAA"
    df.loc[m, "team"] = np.where(df.loc[m, "year"] == 2022, "Alfa Romeo", "Kick Sauber")
    df["team"] = df["team"].map(einheitlicher_teamname)
    assert find_switchers(df, min_laps=10).empty


def test_stage_c_driver_signal_follows_driver():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    assert r.loc[0, "share_as_driver"] > 0.8
    assert r.loc[0, "n_new_laps"] == 60 and r.loc[0, "chance"] == 0.25


def test_stage_c_team_signal_follows_car():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0, wechsel={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    assert r.loc[0, "share_as_new_team_driver"] > 0.8 and r.loc[0, "share_as_driver"] < 0.3


def test_stage_c_shares_sum_to_one_and_old_mate_counted():
    # Runden des Wechslers im neuen Team sehen aus wie die des alten Teamkollegen
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    cols = merkmalsspalten()
    bbb = df.loc[df["driver"] == "BBB", cols].mean().to_numpy()
    new_aaa = (df["driver"] == "AAA") & (df["team"] == "T2")
    df.loc[new_aaa, cols] = bbb + np.random.default_rng(1).normal(scale=0.3, size=(new_aaa.sum(), len(cols)))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    shares = r.loc[0, ["share_as_driver", "share_as_new_team_driver", "share_as_old_team_mate", "share_other"]]
    assert abs(shares.sum() - 1) < 1e-9 and r.loc[0, "share_as_old_team_mate"] > 0.8


def test_stage_c_skip_races_removes_test_laps():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10, skip_races=["2023-01"])
    assert r.loc[0, "n_new_laps"] == 40


def test_stage_c_parallel_matches_sequential():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0, wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)}))
    seq = run_stage_c(df, "logreg_l2", min_laps=10, n_jobs=1)
    par = run_stage_c(df, "logreg_l2", min_laps=10, n_jobs=2)
    assert len(seq) == 2
    pd.testing.assert_frame_equal(seq, par)


def test_stage_c_pred_counts_cover_all_test_laps():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10)
    counts = dict(item.split(":") for item in r.loc[0, "pred_counts"].split())
    assert sum(int(v) for v in counts.values()) == r.loc[0, "n_new_laps"]
    assert int(counts["AAA"]) / r.loc[0, "n_new_laps"] == r.loc[0, "share_as_driver"]


def _stint(df):
    sw = find_switchers(df, min_laps=10).iloc[0]
    return sw, ((df["driver"] == sw.driver) & (df["team"] == sw.new_team) & (df["race_id"] >= sw.first_new_race)).to_numpy()


def test_switch_folds_never_train_on_a_test_race():
    # Review: Runden des neuen Teamkollegen aus dem Testrennen durften nicht im Training sein
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})          # 4 Rennen im neuen Team
    sw, stint = _stint(df)
    folds = _switch_folds(df, sw, skip={"2023-02"}, n_folds=2)
    assert len(folds) == 2
    races = df["race_id"].to_numpy()
    for train, test in folds:
        assert not set(races[train]) & set(races[test])
        assert not (train & stint).any() and (test <= stint).all()
    tested = np.logical_or.reduce([t for _, t in folds])
    assert (tested == (stint & (races != "2023-02"))).all()          # Tuning-Rennen nie im Test


def test_switch_folds_without_folds_is_old_design():
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 2)})
    sw, stint = _stint(df)
    (train, test), = _switch_folds(df, sw, skip=set(), n_folds=None)
    assert (train == ~stint).all() and (test == stint).all()


def test_stage_c_race_folds_count_all_test_laps():
    df = rennmittel_abziehen(kuenstliche_runden(fahrersignal=3.0, wechsel={"AAA": ("T2", 2)}))
    r = run_stage_c(df, "logreg_l2", min_laps=10, race_folds=2)
    assert r.loc[0, "n_new_laps"] == 80 and r.loc[0, "race_folds"] == 2
    assert r.loc[0, "share_as_driver"] > 0.8


def test_moved_team_per_lap_against_last_team_of_previous_year():
    # 6 Rennen, 3 je Jahr: 2022-01..03, 2023-01..03. AAA wechselt ab Rennen 4 (2023-02) zu T2 (wie Tsunoda 2025),
    # CCC fährt 2023-01 kurz für T1 und kehrt zurück (wie Lawson 2025), BBB bleibt.
    df = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 4)})
    df.loc[(df["driver"] == "CCC") & (df["race_id"] == "2023-01"), "team"] = "T1"
    laps = df[df["year"] == 2023]
    moved = pd.Series(moved_team(laps, df, 2023), index=laps.index)
    by = laps.assign(m=moved).groupby(["driver", "race_id"])["m"].all()
    assert not by[("AAA", "2023-01")] and by[("AAA", "2023-02")] and by[("AAA", "2023-03")]
    assert by[("CCC", "2023-01")] and not by[("CCC", "2023-02")]
    assert not by.loc["BBB"].any()


def test_moved_team_driver_without_previous_year_is_false():
    df = kuenstliche_runden(anzahl_rennen=6)
    df = df[~((df["driver"] == "DDD") & (df["year"] == 2022))]
    laps = df[df["year"] == 2023]
    assert not moved_team(laps, df, 2023)[(laps["driver"] == "DDD").to_numpy()].any()
