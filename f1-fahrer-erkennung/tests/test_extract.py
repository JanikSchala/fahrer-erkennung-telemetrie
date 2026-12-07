import fastf1
import numpy as np
import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError

from src.konstanten import BESCHREIBENDE_SPALTEN, merkmalsspalten
from src.extract import extract_race, run_extraction


def _fake_df(y, r):
    cols = list(BESCHREIBENDE_SPALTEN) + merkmalsspalten()
    return pd.DataFrame(np.zeros((3, len(cols))), columns=cols)


def test_skips_existing_files(tmp_path):
    (tmp_path / "2024_01.parquet").write_bytes(b"x")
    calls = []
    log = run_extraction([2024], tmp_path, tmp_path / "c", rounds_fn=lambda y: [(1, "Bahrain")],
                         extract_fn=lambda y, r: calls.append(r))
    assert log["status"].tolist() == ["skipped_exists"] and calls == []


def test_error_in_one_race_does_not_stop_run(tmp_path):
    def boom(y, r):
        if r == 2:
            raise RuntimeError("DataNotLoadedError")
        return _fake_df(y, r)
    log = run_extraction([2024], tmp_path, tmp_path / "c",
                         rounds_fn=lambda y: [(1, "A"), (2, "B"), (3, "C")], extract_fn=boom)
    assert log["status"].tolist() == ["ok", "error", "ok"]
    assert (tmp_path / "2024_01.parquet").exists() and not (tmp_path / "2024_02.parquet").exists()
    assert "DataNotLoadedError" in log.loc[1, "message"]


def test_empty_race_is_logged_not_written(tmp_path):
    log = run_extraction([2024], tmp_path, tmp_path / "c", rounds_fn=lambda y: [(1, "A")],
                         extract_fn=lambda y, r: pd.DataFrame())
    assert log["status"].tolist() == ["empty"] and not list(tmp_path.glob("*.parquet"))


def test_fastf1_rate_limit_is_waited_out_and_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extract.RATE_LIMIT_WAIT", 0)
    calls = []

    def flaky(y, r):
        calls.append(r)
        if len(calls) < 3:
            raise RateLimitExceededError("any API: 500 calls/h")   # Text ohne das Wort "rate"
        return _fake_df(y, r)
    log = run_extraction([2024], tmp_path, tmp_path / "c", rounds_fn=lambda y: [(1, "A")],
                         extract_fn=flaky)
    assert log["status"].tolist() == ["ok"] and len(calls) == 3


def test_rate_limit_while_listing_rounds_does_not_abort_run(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extract.RATE_LIMIT_WAIT", 0)
    attempts = []

    def rounds(y):
        attempts.append(y)
        if len(attempts) == 1:
            raise RateLimitExceededError("any API: 500 calls/h")
        return [(1, "A")]
    log = run_extraction([2024], tmp_path, tmp_path / "c", rounds_fn=rounds,
                         extract_fn=lambda y, r: _fake_df(y, r))
    assert log["status"].tolist() == ["ok"]


def test_persistent_failure_listing_rounds_is_logged_and_next_year_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extract.RATE_LIMIT_WAIT", 0)

    def rounds(y):
        if y == 2023:
            raise RuntimeError("Schedule kaputt")
        return [(1, "A")]
    log = run_extraction([2023, 2024], tmp_path, tmp_path / "c", rounds_fn=rounds,
                         extract_fn=lambda y, r: _fake_df(y, r))
    assert log["status"].tolist() == ["error", "ok"] and "Schedule kaputt" in log.loc[0, "message"]


@pytest.mark.network
def test_extract_race_real_bahrain_2024(tmp_path):
    fastf1.Cache.enable_cache(str(tmp_path))
    df = extract_race(2024, 1)
    assert 300 <= len(df) <= 440
    assert list(df.columns) == list(BESCHREIBENDE_SPALTEN) + merkmalsspalten()
    assert not df[merkmalsspalten()].isna().any().any() and "VER" in set(df["driver"])


def _td(s):
    return pd.to_timedelta(s, unit="s")


def test_gap_ahead_is_time_since_other_car_crossed_line():
    from src.extract import gap_ahead
    laps = pd.DataFrame({
        "Driver": ["A", "B", "A", "B"],
        "LapNumber": [1, 1, 2, 2],
        "LapStartTime": _td([0.0, 0.5, 90.0, 92.0]),
        "Time": _td([90.0, 92.0, 180.0, 181.0]),
    })
    g = gap_ahead(laps)
    # B Runde 2 startet bei 92,0; zuletzt kreuzte A bei 90,0 die Linie -> 2,0 s
    assert g.iloc[3] == pytest.approx(2.0)
    # A Runde 2 startet bei 90,0; B kreuzte zuletzt bei 0,5 (Start Runde 1) nicht als Rundenende -> nur Rundenenden zählen
    assert np.isnan(g.iloc[2])
    # erste Runde: niemand hat vorher eine Runde beendet
    assert np.isnan(g.iloc[0])


def test_gap_ahead_ignores_own_crossings():
    from src.extract import gap_ahead
    laps = pd.DataFrame({
        "Driver": ["A", "A", "B"],
        "LapNumber": [1, 2, 1],
        "LapStartTime": _td([0.0, 90.0, 85.0]),
        "Time": _td([90.0, 180.0, 175.0]),
    })
    g = gap_ahead(laps)
    # A Runde 2 startet bei 90; nur A selbst hat davor (bei 90) gekreuzt -> kein Vordermann bekannt
    assert np.isnan(g.iloc[1])


def test_main_passes_session_and_out_dir(tmp_path, monkeypatch):
    import src.extract as ex
    seen = {}

    def fake_run(years, out_dir=None, cache_dir=None, force=False, rounds_fn=None, extract_fn=None):
        seen.update(years=years, out_dir=out_dir, extract_fn=extract_fn)
        return pd.DataFrame(columns=["year", "round", "event", "status", "rows", "message"])

    monkeypatch.setattr(ex, "run_extraction", fake_run)
    ex.main(["--years", "2019", "--session", "Q", "--out-dir", str(tmp_path / "q"),
             "--log", str(tmp_path / "log.csv")])
    assert seen["years"] == [2019] and seen["out_dir"] == tmp_path / "q"
    assert seen["extract_fn"].keywords["session"] == "Q"
    assert seen["extract_fn"].keywords["min_clean_laps"] == ex.MIN_CLEAN_LAPS_QUALI
    assert (tmp_path / "log.csv").exists()


def test_main_gaps_mode_uses_race_gaps(tmp_path, monkeypatch):
    import src.extract as ex
    seen = {}

    def fake_run(years, out_dir=None, cache_dir=None, force=False, rounds_fn=None, extract_fn=None):
        seen.update(extract_fn=extract_fn)
        return pd.DataFrame(columns=["year", "round", "event", "status", "rows", "message"])

    monkeypatch.setattr(ex, "run_extraction", fake_run)
    ex.main(["--years", "2022", "--gaps", "--out-dir", str(tmp_path / "t"), "--log", str(tmp_path / "l.csv")])
    assert seen["extract_fn"].func is ex.race_gaps


def test_main_rejects_unknown_session(tmp_path, monkeypatch):
    import src.extract as ex
    monkeypatch.setattr(ex, "run_extraction", lambda *a, **k: pytest.fail("darf nicht laden"))
    with pytest.raises(SystemExit):
        ex.main(["--session", "q", "--out-dir", str(tmp_path), "--log", str(tmp_path / "l.csv")])


def test_gap_ahead_ignores_laps_without_times():
    from src.extract import gap_ahead
    laps = pd.DataFrame({
        "Driver": ["A", "B", "B"],
        "LapNumber": [1, 1, 2],
        "LapStartTime": _td([0.0, 1.0, np.nan]),
        "Time": _td([90.0, np.nan, 185.0]),
    })
    g = gap_ahead(laps)
    assert np.isnan(g.iloc[2])                       # ohne Startzeit kein Abstand
    assert np.isnan(g.iloc[0]) and np.isnan(g.iloc[1])
