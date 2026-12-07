"""Datensatz laden und aufbereiten."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.konstanten import (KANAELE, REIFENMISCHUNGEN, KONTROLL_SPALTEN, MERKMALSORDNER, RASTERPUNKTE, MINDESTRUNDEN_JE_FAHRER, MINDESTSAISONS,
                        merkmalsspalten, einheitlicher_teamname)


def grid_of(df: pd.DataFrame) -> int:
    """Rasterpunkte je Kanal in diesem DataFrame (400 nach der Extraktion, weniger nach coarsen)."""
    return sum(1 for c in df.columns if c.startswith("speed_") and c[6:].isdigit())


def coarsen(df: pd.DataFrame, grid: int) -> pd.DataFrame:
    """Raster vergröbern: Mittel über Blöcke benachbarter Punkte; Gang als Stufe (erster Wert des Blocks)."""
    old = grid_of(df)
    if old % grid:
        raise ValueError(f"{old} Punkte lassen sich nicht in {grid} gleich große Blöcke teilen")
    k = old // grid
    new_cols = {}
    for ch in KANAELE:
        m = df[[f"{ch}_{i:03d}" for i in range(old)]].to_numpy(dtype=float).reshape(len(df), grid, k)
        vals = m[:, :, 0] if ch == "gear" else m.mean(axis=2)
        for i in range(grid):
            new_cols[f"{ch}_{i:03d}"] = vals[:, i]
    drop = [f"{ch}_{i:03d}" for ch in KANAELE for i in range(old)]
    rest = df.drop(columns=drop)
    meta = [c for c in rest.columns if c not in merkmalsspalten(grid)]
    out = pd.concat([rest[meta], pd.DataFrame(new_cols, index=df.index)], axis=1)
    other = [c for c in rest.columns if c not in meta]
    return pd.concat([out, rest[other]], axis=1)


def load_features(feature_dir: Path = MERKMALSORDNER) -> pd.DataFrame:
    """Alle Parquets eines Ordners; team normalisiert, Originalname in team_raw."""
    files = sorted(Path(feature_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"keine Parquet-Dateien in {feature_dir}")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df["team_raw"] = df["team"]
    df["team"] = df["team"].map(einheitlicher_teamname)
    df = df.sort_values(["race_id", "driver", "lap_number"]).reset_index(drop=True)
    return df


def subtract_race_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Pro Rennen das mittlere Profil abziehen (Streckeneffekt)."""
    out = df.copy()
    cols = merkmalsspalten(grid_of(df))
    out[cols] = out[cols].astype(float) - out.groupby("race_id")[cols].transform("mean")
    return out


def subtract_team_mean(df: pd.DataFrame, drop_single: bool = True) -> pd.DataFrame:
    """Pro Rennen und Team das mittlere Profil aller Runden des Teams abziehen (Auto herausrechnen).

    Ungewichtet über Runden, also ohne Fahrernamen. Übrig bleibt, wie sich ein Fahrer vom Teamkollegen
    unterscheidet. drop_single entfernt Teams mit nur einem Fahrer im Rennen (dort bliebe vom Fahrer
    nichts übrig). Spalte team_n_drivers: wie viele Fahrer des Teams in diesem Rennen gewertet sind.
    """
    keys = [df["race_id"], df["team"]]
    n = df.groupby(keys)["driver"].transform("nunique").rename("team_n_drivers")
    out = pd.concat([df, n], axis=1)
    if drop_single:
        out = out[out["team_n_drivers"] >= 2].copy()
    cols = merkmalsspalten(grid_of(out))
    out[cols] = out[cols].astype(float) - out.groupby(["race_id", "team"])[cols].transform("mean")
    return out


def team_relative(df: pd.DataFrame, drivers) -> pd.DataFrame:
    """Teamrelative Merkmale für die Fahrer `drivers`: das Teammittel über alle Fahrer des Teams im
    Rennen abziehen (das Auto, auch mit einem nicht geeigneten Teamkollegen), erst danach filtern."""
    out = subtract_team_mean(df)
    return out[out["driver"].isin(set(drivers))].reset_index(drop=True)


def subtract_race_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Pro Rennen eine Gerade über die Rundennummer abziehen: Rennmittel plus Kraftstoff-Trend.

    Für jedes Rennen und jedes Merkmal wird merkmal = a + b * rundennummer nach kleinsten Quadraten
    angepasst und abgezogen. Wie beim Rennmittel fließt nur das Rennen ein, nie der Fahrer.
    """
    out = df.copy()
    cols = merkmalsspalten(grid_of(df))
    y = out[cols].to_numpy(dtype=float)
    lap = out["lap_number"].to_numpy(dtype=float)
    res = np.empty_like(y)
    for idx in out.groupby("race_id").indices.values():
        x = np.column_stack([np.ones(len(idx)), lap[idx]])
        beta, *_ = np.linalg.lstsq(x, y[idx], rcond=None)
        res[idx] = y[idx] - x @ beta
    out[cols] = res
    return out


def _per_driver(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("driver")
              .agg(laps=("race_id", "size"), seasons=("year", "nunique"), races=("race_id", "nunique"),
                   teams=("team", lambda s: ", ".join(sorted(s.unique()))))
              .reset_index())


def eligible_drivers(df: pd.DataFrame, min_laps: int = MINDESTRUNDEN_JE_FAHRER,
                     min_seasons: int = MINDESTSAISONS) -> list[str]:
    """Fahrer mit mindestens min_laps Runden aus mindestens min_seasons Saisons (sortiert)."""
    p = _per_driver(df)
    return sorted(p.loc[(p["laps"] >= min_laps) & (p["seasons"] >= min_seasons), "driver"])


def feature_matrix(df: pd.DataFrame, channels: tuple[str, ...] | None = None) -> np.ndarray:
    """Die Telemetrie-Merkmale als float-Matrix (Runden x 1605 beim vollen Raster).

    channels wählt Kanäle aus, z. B. ("speed", "throttle"); dann nur deren Rasterpunkte, ohne Skalare.
    """
    if channels is None:
        return df[merkmalsspalten(grid_of(df))].to_numpy(dtype=float)
    grid = grid_of(df)
    return df[[f"{ch}_{i:03d}" for ch in channels for i in range(grid)]].to_numpy(dtype=float)


def nuisance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Kontrollmerkmale: Reifenmischung (One-Hot), Reifenalter, Rundennummer, Sektorzeiten, Speed-Traps, DRS-Anteil.

    Sektorzeiten, Speed-Traps und DRS-Anteil werden relativ zum Rennmittel genommen (sonst lernt das Kontrollmodell
    die Strecke); fehlende Werte werden mit 0 gefüllt, also mit dem Rennmittel.
    """
    # FastF1 liefert fehlende Mischungen teils als Text "None" statt als NaN.
    comp = df["compound"].fillna("UNKNOWN").astype(str).str.upper()
    comp = comp.where(comp.isin(REIFENMISCHUNGEN), "UNKNOWN")                    # auch "None", "nan", "TEST_UNKNOWN"
    compound = pd.get_dummies(pd.Categorical(comp, categories=REIFENMISCHUNGEN), dtype=float)
    num = df[["tyre_life", "lap_number"]].astype(float)
    num = num.fillna(num.median())
    timing = df[list(KONTROLL_SPALTEN)].astype(float)
    timing = (timing - timing.groupby(df["race_id"]).transform("mean")).fillna(0.0)
    return np.hstack([compound.to_numpy(), num.to_numpy(), timing.to_numpy()])


def dataset_report(df: pd.DataFrame, min_laps: int = MINDESTRUNDEN_JE_FAHRER) -> dict[str, pd.DataFrame]:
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


def _channel(ch: str, grid: int = RASTERPUNKTE) -> list[str]:
    return [f"{ch}_{i:03d}" for i in range(grid)]


def drop_broken_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Runden mit Sensorausfall entfernen: Bremse über die halbe Runde oder kein Gangwechsel."""
    broken = (df["brk_mean"] > 0.5) | (df["gear_changes"] == 0)
    return df[~broken].reset_index(drop=True)


def normalize_throttle(df: pd.DataFrame, plateau_quantile: float = 0.9) -> pd.DataFrame:
    """Gas jeder Runde auf ihr eigenes Vollgas-Niveau normieren (Sensorkalibrierung 98/99/100 %).

    Das Vollgas-Niveau ist das 90-%-Quantil der Gaswerte der Runde. Es wird pro Runde bestimmt,
    damit der Fahrername (das Label) nicht in die Aufbereitung einfließt. Danach werden thr_mean,
    thr_full und thr_mod aus dem normierten Raster neu berechnet, genau wie in der Extraktion.
    """
    out = df.copy()
    cols = _channel("throttle", grid_of(df))
    thr = out[cols].to_numpy(dtype=float)
    level = np.quantile(thr, plateau_quantile, axis=1)
    level = np.where(level > 50, level, 100.0)            # ohne Vollgas-Anteil nicht skalieren
    thr = np.clip(thr * (100.0 / level)[:, None], 0.0, 100.0)
    out[cols] = thr
    out["thr_mean"] = thr.mean(axis=1)
    out["thr_full"] = (thr > 98).mean(axis=1)
    out["thr_mod"] = np.std(np.diff(thr, axis=1), axis=1)
    return pd.concat([out, pd.Series(level, index=out.index, name="throttle_level")], axis=1)


def drop_misaligned_laps(df: pd.DataFrame, min_corr: float = 0.9) -> pd.DataFrame:
    """Runden entfernen, die nicht zum Rest des Rennens passen: Runde 1 (stehender Start) und Runden,
    deren Geschwindigkeitsprofil mit dem Rennmittel schwächer als min_corr korreliert.

    Nutzt nur das Rennen, nicht den Fahrer. Die Korrelation steht danach in der Spalte align_corr.
    """
    sp = df[_channel("speed", grid_of(df))].to_numpy(dtype=float)
    mean = pd.DataFrame(sp, index=df.index).groupby(df["race_id"]).transform("mean").to_numpy()
    a = sp - sp.mean(axis=1, keepdims=True)
    b = mean - mean.mean(axis=1, keepdims=True)
    corr = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    out = pd.concat([df, pd.Series(corr, index=df.index, name="align_corr")], axis=1)
    keep = (out["lap_number"] > 1) & (out["align_corr"] >= min_corr)
    return out[keep].reset_index(drop=True)


def align_laps(df: pd.DataFrame, max_shift: int = 3) -> pd.DataFrame:
    """Jede Runde global um höchstens max_shift Rasterpunkte verschieben, sodass ihr Geschwindigkeitsprofil
    am besten zum Rennmittel passt (Korrelation). Alle Kanäle werden gleich verschoben; die Runde ist ein
    Kreis, deshalb wird zyklisch verschoben. Nutzt nur das Rennen, nie den Fahrer. Spalte align_shift."""
    out = df.copy()
    grid = grid_of(df)
    speed = df[[f"speed_{i:03d}" for i in range(grid)]].to_numpy(dtype=float)
    shifts = np.zeros(len(df), dtype=int)
    candidates = np.arange(-max_shift, max_shift + 1)
    for idx in df.groupby("race_id").indices.values():
        ref = speed[idx].mean(axis=0)
        ref = (ref - ref.mean()) / ref.std()
        scores = []
        for s in candidates:
            lap = np.roll(speed[idx], s, axis=1)
            lap = (lap - lap.mean(axis=1, keepdims=True)) / lap.std(axis=1, keepdims=True)
            scores.append(lap @ ref)
        shifts[idx] = candidates[np.argmax(np.array(scores), axis=0)]
    for ch in KANAELE:
        cols = [f"{ch}_{i:03d}" for i in range(grid)]
        vals = df[cols].to_numpy(dtype=float, copy=True)      # beschreibbar, auch mit Copy-on-Write
        for s in np.unique(shifts[shifts != 0]):
            rows = shifts == s
            vals[rows] = np.roll(vals[rows], s, axis=1)
        out[cols] = vals
    return pd.concat([out, pd.Series(shifts, index=out.index, name="align_shift")], axis=1)


def prepare(df: pd.DataFrame, fuel_trend: bool = True, align: bool = False) -> pd.DataFrame:
    """Gesamte Aufbereitung: Sensorausfälle und schlecht ausgerichtete Runden entfernen,
    Gas je Runde normieren, Streckeneffekt abziehen (mit fuel_trend auch den Kraftstoff-Trend
    über die Rundennummer, sonst nur das Rennmittel)."""
    clean = normalize_throttle(drop_misaligned_laps(drop_broken_laps(df)))
    if align:                                         # Variante: Runden auf das Rennmittel ausrichten
        clean = align_laps(clean)
    return subtract_race_trend(clean) if fuel_trend else subtract_race_mean(clean)
