"""Datensatz laden und aufbereiten."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (FEATURE_DIR, MIN_LAPS_PER_DRIVER, MIN_SEASONS, feature_columns,
                        normalize_team)


def load_features(feature_dir: Path = FEATURE_DIR) -> pd.DataFrame:
    """Alle Parquets eines Ordners; team normalisiert, Originalname in team_raw."""
    files = sorted(Path(feature_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"keine Parquet-Dateien in {feature_dir}")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df["team_raw"] = df["team"]
    df["team"] = df["team"].map(normalize_team)
    df = df.sort_values(["race_id", "driver", "lap_number"]).reset_index(drop=True)
    return df


def subtract_race_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Pro Rennen das mittlere Profil abziehen (Streckeneffekt)."""
    out = df.copy()
    cols = feature_columns()
    out[cols] = out[cols] - out.groupby("race_id")[cols].transform("mean")
    return out


def _per_driver(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("driver")
              .agg(laps=("race_id", "size"), seasons=("year", "nunique"), races=("race_id", "nunique"),
                   teams=("team", lambda s: ", ".join(sorted(s.unique()))))
              .reset_index())


def eligible_drivers(df: pd.DataFrame, min_laps: int = MIN_LAPS_PER_DRIVER,
                     min_seasons: int = MIN_SEASONS) -> list[str]:
    """Fahrer mit mindestens min_laps Runden aus mindestens min_seasons Saisons (sortiert)."""
    p = _per_driver(df)
    return sorted(p.loc[(p["laps"] >= min_laps) & (p["seasons"] >= min_seasons), "driver"])


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Die 305 Merkmalsspalten als float-Matrix (Runden x 305)."""
    return df[feature_columns()].to_numpy(dtype=float)


def nuisance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Kontrollmerkmale: Reifenmischung (One-Hot), Reifenalter, Rundennummer."""
    compound = pd.get_dummies(df["compound"].fillna("UNKNOWN").astype(str), prefix="cmp", dtype=float)
    num = df[["tyre_life", "lap_number"]].astype(float)
    num = num.fillna(num.median())
    return np.hstack([compound.to_numpy(), num.to_numpy()])


def dataset_report(df: pd.DataFrame, min_laps: int = MIN_LAPS_PER_DRIVER) -> dict[str, pd.DataFrame]:
    """Tabellen laps_per_year, laps_per_team, laps_per_driver und drivers_below_min."""
    per_year = (df.groupby("year")
                  .agg(laps=("race_id", "size"), races=("race_id", "nunique"), drivers=("driver", "nunique"))
                  .reset_index())
    per_team = (df.groupby("team")
                  .agg(laps=("race_id", "size"), drivers=("driver", "nunique"), seasons=("year", "nunique"))
                  .reset_index().sort_values("laps", ascending=False, ignore_index=True))
    per_driver = _per_driver(df).sort_values("laps", ascending=False, ignore_index=True)
    below = per_driver[per_driver["laps"] < min_laps].reset_index(drop=True)
    return {"laps_per_year": per_year, "laps_per_team": per_team,
            "laps_per_driver": per_driver, "drivers_below_min": below}
