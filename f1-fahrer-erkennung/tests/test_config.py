from src.config import feature_columns, normalize_team


def test_feature_columns_layout():
    cols = feature_columns()
    assert len(cols) == 4 * 400 + 5 == 1605
    assert cols[0] == "speed_000" and cols[399] == "speed_399"
    assert cols[400] == "throttle_000" and cols[800] == "brake_000" and cols[1200] == "gear_000"
    assert cols[1599] == "gear_399"
    assert cols[1600:] == ["thr_mean", "thr_full", "brk_mean", "gear_changes", "thr_mod"]
    small = feature_columns(grid=100)
    assert len(small) == 405 and small[100] == "throttle_000"


def test_timing_columns_are_meta():
    from src.config import META_COLUMNS, TIMING_COLUMNS
    assert TIMING_COLUMNS == ("sector1_s", "sector2_s", "sector3_s", "trap_i1", "trap_i2", "trap_fl", "trap_st")
    assert set(TIMING_COLUMNS) <= set(META_COLUMNS)


def test_normalize_team_merges_rebrands():
    assert normalize_team("Alfa Romeo") == normalize_team("Kick Sauber")
    assert normalize_team("AlphaTauri") == normalize_team("RB") == normalize_team("Racing Bulls")
    assert normalize_team("Red Bull Racing") != normalize_team("RB")
    assert normalize_team("Unbekannt GmbH") == "Unbekannt GmbH"


def test_control_columns_include_drs():
    from src.config import CONTROL_COLUMNS, META_COLUMNS, TIMING_COLUMNS
    assert CONTROL_COLUMNS == TIMING_COLUMNS + ("drs_open",)
    assert set(CONTROL_COLUMNS) <= set(META_COLUMNS)


def test_old_team_names_2018_to_2021_map_to_current_team():
    from src.config import normalize_team
    assert normalize_team("Force India") == "Aston Martin"
    assert normalize_team("Racing Point") == "Aston Martin"
    assert normalize_team("Renault") == "Alpine"
    assert normalize_team("Toro Rosso") == "Racing Bulls"
