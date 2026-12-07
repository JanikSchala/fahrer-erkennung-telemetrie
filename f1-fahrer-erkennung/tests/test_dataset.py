import numpy as np
import pandas as pd
import pytest

from src.konstanten import RASTERPUNKTE, BESCHREIBENDE_SPALTEN, KENNZAHLEN as SCALAR_COLS, merkmalsspalten
from src.dataset import (dataset_report, eligible_drivers, load_features, nuisance_matrix,
                         subtract_race_mean)
from tests.synthetic import make_synthetic


def test_subtract_race_mean_zero_per_race():
    df = subtract_race_mean(make_synthetic())
    assert df.groupby("race_id")[merkmalsspalten()].mean().abs().to_numpy().max() < 1e-9


def test_eligible_drivers_needs_laps_and_seasons():
    df = make_synthetic()                       # 20 Runden x 6 Rennen = 120 je Fahrer, 2 Saisons
    assert eligible_drivers(df, min_laps=100, min_seasons=2) == ["AAA", "BBB", "CCC", "DDD"]
    assert eligible_drivers(df, min_laps=500) == []
    assert eligible_drivers(df[df["year"] == 2022], min_laps=1, min_seasons=2) == []


def test_nuisance_matrix_rows_and_no_nan():
    df = make_synthetic()
    df.loc[0, "compound"] = None
    df.loc[1, "tyre_life"] = np.nan
    m = nuisance_matrix(df)
    assert m.shape[0] == len(df) and not np.isnan(m).any()


def test_dataset_report_lists_drivers_below_minimum():
    rep = dataset_report(make_synthetic(laps_per_driver=5), min_laps=300)
    assert set(rep["drivers_below_min"]["driver"]) == {"AAA", "BBB", "CCC", "DDD"}
    assert list(rep["laps_per_driver"].columns[:4]) == ["driver", "laps", "seasons", "races"]


def test_load_features_normalizes_team_and_keeps_raw(tmp_path):
    df = make_synthetic(n_races=1, races_per_year=1)
    df["team"] = np.where(df["team"] == "T1", "AlphaTauri", "RB")
    df.drop(columns="team_raw").to_parquet(tmp_path / "2022_01.parquet")
    out = load_features(tmp_path)
    assert set(out["team"]) == {"Racing Bulls"} and set(out["team_raw"]) == {"AlphaTauri", "RB"}
    assert list(out.index) == list(range(len(out)))


def _with_throttle(df, plateau_by_driver):
    """Gas-Profil: halbe Runde Vollgas auf dem Niveau des Fahrers, sonst 40 %."""
    df = df.copy()
    thr = [f"throttle_{i:03d}" for i in range(RASTERPUNKTE)]
    for drv, level in plateau_by_driver.items():
        m = df["driver"] == drv
        prof = np.where(np.arange(RASTERPUNKTE) < RASTERPUNKTE // 2, level, 40.0)
        df.loc[m, thr] = np.tile(prof, (m.sum(), 1))
    return df


def test_normalize_throttle_removes_sensor_calibration():
    from src.dataset import normalize_throttle
    df = _with_throttle(make_synthetic(), {"AAA": 98.0, "BBB": 100.0, "CCC": 99.0, "DDD": 100.0})
    out = normalize_throttle(df)
    thr = [f"throttle_{i:03d}" for i in range(RASTERPUNKTE)]
    for drv in ("AAA", "BBB", "CCC"):
        assert out.loc[out["driver"] == drv, thr].to_numpy().max() == pytest.approx(100.0)
    a = out[out["driver"] == "AAA"].iloc[0]; b = out[out["driver"] == "BBB"].iloc[0]
    assert a["thr_full"] == pytest.approx(b["thr_full"]) == pytest.approx(0.5)
    assert a["thr_mean"] == pytest.approx(b["thr_mean"], abs=1.0)
    assert out[thr].to_numpy().max() <= 100.0


def test_drop_broken_laps():
    from src.dataset import drop_broken_laps
    df = make_synthetic()
    df["brk_mean"], df["gear_changes"] = 0.15, 40.0          # normale Runden
    df.loc[[3, 7], "brk_mean"] = 1.0
    df.loc[11, "gear_changes"] = 0
    assert len(drop_broken_laps(df)) == len(df) - 3


def test_nuisance_matrix_treats_string_none_as_unknown():
    df = make_synthetic()
    df["compound"] = "SOFT"
    df.loc[0, "compound"] = None
    df.loc[1, "compound"] = "None"              # so steht es in den echten Parquet-Dateien
    m = nuisance_matrix(df)
    assert m.shape[1] == 6 + 2 + 8              # 6 feste Mischungen + Reifenalter, Rundennummer + 7 Zeiten/Speed-Traps + DRS
    assert m[0, 5] == 1.0 and m[1, 5] == 1.0                     # Spalte UNKNOWN


def test_nuisance_timing_is_relative_to_race_and_filled():
    df = make_synthetic()
    df.loc[df["race_id"] == df["race_id"].iloc[0], "sector1_s"] += 100.0   # langsame Strecke
    df.loc[5, "trap_st"] = np.nan
    m = nuisance_matrix(df)
    s1 = m[:, -8]
    per_race = pd.Series(s1).groupby(df["race_id"].to_numpy()).mean()
    assert np.allclose(per_race, 0.0, atol=1e-9)                          # Streckeneffekt raus
    assert not np.isnan(m).any()


def test_coarsen_averages_blocks_and_keeps_steps():
    from src.dataset import coarsen
    df = make_synthetic()
    df[[f"speed_{i:03d}" for i in range(RASTERPUNKTE)]] = np.arange(RASTERPUNKTE, dtype=float)
    df[[f"gear_{i:03d}" for i in range(RASTERPUNKTE)]] = np.repeat([3.0, 4.0], RASTERPUNKTE // 2)
    out = coarsen(df, 100)
    assert out.filter(regex=r"^speed_\d+$").shape[1] == 100 and "speed_100" not in out
    assert out["speed_000"].iloc[0] == pytest.approx(np.mean(np.arange(RASTERPUNKTE // 100)))   # Blockmittel
    assert set(np.unique(out.filter(regex=r"^gear_\d+$").to_numpy())) == {3.0, 4.0}          # Gang bleibt Stufe
    assert out[list(BESCHREIBENDE_SPALTEN)].equals(df[list(BESCHREIBENDE_SPALTEN)])                       # Metadaten unverändert
    assert set(merkmalsspalten(rasterpunkte=100)) <= set(out.columns)


def test_dataset_functions_follow_grid_of_frame():
    from src.dataset import coarsen, feature_matrix, prepare
    small = coarsen(make_synthetic(), 100)
    assert feature_matrix(small).shape[1] == 405
    p = prepare(small)
    assert p.groupby("race_id")[merkmalsspalten(rasterpunkte=100)].mean().abs().to_numpy().max() < 1e-9


def _with_speed_profile(df):
    """Alle Runden: gleiche Sinus-Kurve plus etwas Rauschen (wie echte, gut ausgerichtete Runden)."""
    df = df.copy()
    base = 200 + 80 * np.sin(np.linspace(0, 6 * np.pi, RASTERPUNKTE))
    noise = np.random.default_rng(1).normal(scale=3, size=(len(df), RASTERPUNKTE))
    df[[f"speed_{i:03d}" for i in range(RASTERPUNKTE)]] = base + noise
    return df


def test_drop_misaligned_laps_removes_lap1_and_shifted_laps():
    from src.dataset import drop_misaligned_laps
    df = _with_speed_profile(make_synthetic())
    df.loc[0, "lap_number"] = 1                                   # stehender Start
    cols = [f"speed_{i:03d}" for i in range(RASTERPUNKTE)]
    df.loc[5, cols] = df.loc[5, cols].to_numpy()[::-1]            # falsch ausgerichtete Runde
    out = drop_misaligned_laps(df)
    assert len(out) == len(df) - 2
    assert 1 not in out["lap_number"].tolist()
    assert "align_corr" in out and out["align_corr"].min() >= 0.9


def test_drop_misaligned_laps_ignores_driver_labels():
    from src.dataset import drop_misaligned_laps
    df = _with_speed_profile(make_synthetic())
    shuffled = df.assign(driver=np.random.default_rng(2).permutation(df["driver"].to_numpy()))
    assert drop_misaligned_laps(df)["align_corr"].equals(drop_misaligned_laps(shuffled)["align_corr"])


def test_normalize_throttle_per_lap_without_driver_label():
    from src.dataset import normalize_throttle
    df = _with_throttle(make_synthetic(), {"AAA": 98.0, "BBB": 100.0, "CCC": 99.0, "DDD": 100.0})
    thr = [f"throttle_{i:03d}" for i in range(RASTERPUNKTE)]
    first = df.index[df["driver"] == "AAA"][0]
    df.loc[first, thr] = df.loc[first, thr].to_numpy() * (97.0 / 98.0)   # eine Runde mit anderem Plateau
    out = normalize_throttle(df)
    assert out.loc[first, thr].max() == pytest.approx(100.0)              # jede Runde für sich
    assert out.loc[first, "throttle_level"] == pytest.approx(97.0)
    shuffled = df.assign(driver=np.random.default_rng(3).permutation(df["driver"].to_numpy()))
    assert normalize_throttle(shuffled)[thr].equals(out[thr])             # Fahrername spielt keine Rolle


def test_nuisance_matrix_same_columns_for_any_subset():
    """Train und Test getrennt umgewandelt: Spalten müssen gleich bleiben, auch wenn Mischungen fehlen."""
    df = make_synthetic()
    df["compound"] = "SOFT"
    df.loc[df.index[:10], "compound"] = "INTERMEDIATE"
    full, sub = nuisance_matrix(df), nuisance_matrix(df.iloc[20:])          # sub ohne INTERMEDIATE
    assert full.shape[1] == sub.shape[1]
    assert np.allclose(full[20:, :6], sub[:, :6])                          # One-Hot identisch


def _with_fuel_trend(df, slope=0.05):
    """Jedes Merkmal steigt linear mit der Rundennummer (Kraftstoff), dazu ein fester Versatz je Fahrer."""
    df = df.copy()
    cols = merkmalsspalten()
    offset = df["driver"].map({"AAA": 1.0, "BBB": -1.0, "CCC": 0.5, "DDD": -0.5}).to_numpy()
    rng = np.random.default_rng(4)
    df[cols] = (slope * df["lap_number"].to_numpy()[:, None] + offset[:, None]
                + rng.normal(scale=0.1, size=(len(df), len(cols))))
    return df


def test_subtract_race_trend_removes_lap_trend_keeps_driver():
    from src.dataset import subtract_race_trend
    df = _with_fuel_trend(make_synthetic())
    out = subtract_race_trend(df)
    col = merkmalsspalten()[0]
    for _, g in out.groupby("race_id"):
        assert abs(g[col].mean()) < 1e-9                                   # Rennmittel ist weg
        assert abs(np.corrcoef(g["lap_number"], g[col])[0, 1]) < 1e-6      # Trend über die Runden ist weg
    means = out.groupby("driver")[col].mean()
    assert means["AAA"] - means["BBB"] == pytest.approx(2.0, abs=0.1)     # Fahrerunterschied bleibt


def test_subtract_race_trend_ignores_driver_labels():
    from src.dataset import subtract_race_trend
    df = _with_fuel_trend(make_synthetic())
    shuffled = df.assign(driver=np.random.default_rng(5).permutation(df["driver"].to_numpy()))
    cols = merkmalsspalten()
    assert np.allclose(subtract_race_trend(df)[cols], subtract_race_trend(shuffled)[cols])


def test_prepare_uses_trend_by_default():
    from src.dataset import prepare, subtract_race_trend
    df = _with_speed_profile(_with_fuel_trend(make_synthetic()))
    df["brk_mean"], df["gear_changes"] = 0.15, 40.0
    p = prepare(df)
    col = "speed_010"
    for _, g in p.groupby("race_id"):
        assert abs(np.corrcoef(g["lap_number"], g[col])[0, 1]) < 1e-6


def test_align_laps_undoes_small_shift_in_all_channels():
    from src.dataset import align_laps
    df = _with_speed_profile(make_synthetic())
    chans = {ch: [f"{ch}_{i:03d}" for i in range(RASTERPUNKTE)] for ch in ("speed", "gear")}
    orig = {ch: df.loc[7, c].to_numpy(dtype=float) for ch, c in chans.items()}
    for ch, c in chans.items():
        df.loc[7, c] = np.roll(orig[ch], 2)                       # um 2 Punkte versetzt
    out = align_laps(df, max_shift=3)
    assert out.loc[7, "align_shift"] == -2
    for ch, c in chans.items():
        assert np.allclose(out.loc[7, c].to_numpy(dtype=float), orig[ch])
    assert (out.drop(index=7)["align_shift"].abs() <= 3).all()
    assert out[list(SCALAR_COLS)].equals(df[list(SCALAR_COLS)])


def test_align_laps_ignores_driver_labels():
    from src.dataset import align_laps
    df = _with_speed_profile(make_synthetic())
    shuffled = df.assign(driver=np.random.default_rng(3).permutation(df["driver"].to_numpy()))
    assert align_laps(df)["align_shift"].equals(align_laps(shuffled)["align_shift"])


def test_prepare_with_align_adds_shift_column():
    from src.dataset import prepare
    df = _with_speed_profile(make_synthetic())
    assert "align_shift" in prepare(df, align=True) and "align_shift" not in prepare(df)


def test_align_laps_works_with_copy_on_write():
    from src.dataset import align_laps
    df = _with_speed_profile(make_synthetic())
    cols = [f"speed_{i:03d}" for i in range(RASTERPUNKTE)]
    df.loc[3, cols] = np.roll(df.loc[3, cols].to_numpy(dtype=float), 1)
    with pd.option_context("mode.copy_on_write", True):        # Standard ab pandas 3
        assert align_laps(df).loc[3, "align_shift"] == -1


def test_subtract_team_mean_zero_per_team_and_race():
    from src.dataset import subtract_team_mean
    out = subtract_team_mean(make_synthetic())
    means = out.groupby(["race_id", "team"])[merkmalsspalten()].mean()
    assert np.allclose(means.to_numpy(), 0, atol=1e-9)


def test_subtract_team_mean_ignores_driver_labels():
    from src.dataset import subtract_team_mean
    df = make_synthetic()
    shuffled = df.assign(driver=df.groupby(["race_id", "team"])["driver"].transform(
        lambda d: np.random.default_rng(4).permutation(d.to_numpy())))
    a, b = subtract_team_mean(df, drop_single=False), subtract_team_mean(shuffled, drop_single=False)
    assert np.allclose(a[merkmalsspalten()].to_numpy(), b[merkmalsspalten()].to_numpy())


def test_subtract_team_mean_drops_single_driver_teams():
    from src.dataset import subtract_team_mean
    df = make_synthetic()
    df = df[~((df["driver"] == "BBB") & (df["race_id"] == "2022-01"))]
    out = subtract_team_mean(df)
    assert not ((out["race_id"] == "2022-01") & (out["team"] == "T1")).any()
    assert (out["team_n_drivers"] >= 2).all()
    kept = subtract_team_mean(df, drop_single=False)
    assert ((kept["race_id"] == "2022-01") & (kept["team"] == "T1")).sum() == 20


def test_team_relative_keeps_driver_with_ineligible_teammate():
    # Review: Teammittel über alle Fahrer bilden (das Auto), erst danach auf die geeigneten Fahrer filtern
    from src.dataset import subtract_team_mean, team_relative
    df = make_synthetic(n_races=4)
    out = team_relative(df, ["AAA", "CCC", "DDD"])                    # BBB (Teamkollege von AAA) nicht geeignet
    assert set(out["driver"]) == {"AAA", "CCC", "DDD"} and (out["driver"] == "AAA").sum() == 80
    full = subtract_team_mean(df)
    col = merkmalsspalten()[0]
    assert np.allclose(out.loc[out["driver"] == "AAA", col].to_numpy(), full.loc[full["driver"] == "AAA", col].to_numpy())
    assert out.index.equals(pd.RangeIndex(len(out)))
