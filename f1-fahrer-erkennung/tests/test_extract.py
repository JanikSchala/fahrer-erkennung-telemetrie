import fastf1
import numpy as np
import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError

from src.config import META_COLUMNS, feature_columns
from src.extract import extract_race, run_extraction


def _fake_df(y, r):
    cols = list(META_COLUMNS) + feature_columns()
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
    assert list(df.columns) == list(META_COLUMNS) + feature_columns()
    assert not df[feature_columns()].isna().any().any() and "VER" in set(df["driver"])
