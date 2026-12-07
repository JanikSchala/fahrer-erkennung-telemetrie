"""Künstliche Rundendaten im Format von load_features, mit steuerbarem Fahrer- und Team-Signal."""
import numpy as np
import pandas as pd

from src.konstanten import BESCHREIBENDE_SPALTEN, merkmalsspalten

DEFAULT_TEAMS = {"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD")}


def make_synthetic(n_races=6, races_per_year=3, drivers_by_team=None, laps_per_driver=20,
                   driver_signal=1.0, team_signal=0.0, switch=None, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = drivers_by_team or DEFAULT_TEAMS
    switch = switch or {}
    n_feat = len(merkmalsspalten())
    drivers = [d for ds in teams.values() for d in ds]
    driver_vec = {d: rng.normal(size=n_feat) for d in drivers}
    team_vec = {t: rng.normal(size=n_feat) for t in teams}
    home_team = {d: t for t, ds in teams.items() for d in ds}

    meta, feats = [], []
    for i in range(n_races):
        year = 2022 + i // races_per_year
        rnd = i % races_per_year + 1
        race_id = f"{year}-{rnd:02d}"
        track = rng.normal(scale=2.0, size=n_feat)          # Streckeneffekt
        for d in drivers:
            team = home_team[d]
            if d in switch and i >= switch[d][1]:
                team = switch[d][0]
            for lap in range(laps_per_driver):
                x = (track + rng.normal(size=n_feat)
                     + driver_signal * driver_vec[d] + team_signal * team_vec[team])
                feats.append(x)
                meta.append(dict(race_id=race_id, year=year, round=rnd, event=f"Race {i}",
                                 driver=d, team=team, lap_number=lap + 2,
                                 lap_time_s=90 + rng.normal(), compound=rng.choice(["SOFT", "MEDIUM", "HARD"]),
                                 tyre_life=float(rng.integers(1, 30)), stint=float(rng.integers(1, 4)),
                                 sector1_s=30 + rng.normal(), sector2_s=40 + rng.normal(), sector3_s=20 + rng.normal(),
                                 trap_i1=230 + rng.normal(), trap_i2=250 + rng.normal(),
                                 trap_fl=280 + rng.normal(), trap_st=300 + rng.normal(),
                                 drs_open=rng.uniform(0, 0.2)))
    df = pd.DataFrame(meta, columns=list(BESCHREIBENDE_SPALTEN))
    df = pd.concat([df, pd.DataFrame(np.array(feats), columns=merkmalsspalten())], axis=1)
    df["team_raw"] = df["team"]
    return df
