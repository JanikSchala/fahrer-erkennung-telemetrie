from src.config import feature_columns, normalize_team


def test_feature_columns_layout():
    cols = feature_columns()
    assert len(cols) == 305
    assert cols[0] == "speed_000" and cols[99] == "speed_099"
    assert cols[100] == "throttle_000" and cols[299] == "brake_099"
    assert cols[300:] == ["thr_mean", "thr_full", "brk_mean", "gear_changes", "thr_mod"]


def test_normalize_team_merges_rebrands():
    assert normalize_team("Alfa Romeo") == normalize_team("Kick Sauber")
    assert normalize_team("AlphaTauri") == normalize_team("RB") == normalize_team("Racing Bulls")
    assert normalize_team("Red Bull Racing") != normalize_team("RB")
    assert normalize_team("Unbekannt GmbH") == "Unbekannt GmbH"
