"""Extraktion der Rundenmerkmale aus FastF1, Rennen für Rennen."""
import argparse
import functools
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.konstanten import (FASTF1_ZWISCHENSPEICHER, DATENORDNER, MERKMALSORDNER, RASTERPUNKTE, HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN,
                        BESCHREIBENDE_SPALTEN, SCHNELLE_RUNDE_FAKTOR, SAISONS, merkmalsspalten)

MIN_POINTS = 200          # weniger Messpunkte pro Runde: unbrauchbar
MIN_CLEAN_LAPS = 100      # weniger saubere Runden im Rennen: leer
MIN_CLEAN_LAPS_QUALI = 20 # Qualifying: wenige schnelle Runden je Fahrer
RATE_LIMIT_WAIT = 600     # Sekunden, bei echtem Rate-Limit (FastF1: 500 Aufrufe pro Stunde)
RATE_LIMIT_RETRIES = 8


def lap_features(car: pd.DataFrame) -> np.ndarray | None:
    """1605 Merkmale einer Runde (Speed, Gas, Bremse, Gang auf RASTERPUNKTE Punkten + 5 Skalare) oder None."""
    if len(car) < MIN_POINTS:
        return None
    raw = car[["Distance", "Speed", "Throttle", "Brake", "nGear"]].to_numpy(dtype=float)
    if np.isnan(raw).any():      # NaN in den Rohdaten, auch zwischen den Rasterpunkten
        return None
    d = car["Distance"].to_numpy(dtype=float)
    if not d[-1] > 0:
        return None
    d = d / d[-1]
    g = np.linspace(0, 1, RASTERPUNKTE)
    sp = np.interp(g, d, car["Speed"].to_numpy(dtype=float))
    thr = np.interp(g, d, car["Throttle"].to_numpy(dtype=float))
    brk = np.interp(g, d, car["Brake"].astype(float).to_numpy())
    gear = car["nGear"].to_numpy(dtype=float)
    # Gang ist eine Stufe: den zuletzt gemessenen Gang nehmen, nicht zwischen 3 und 4 interpolieren.
    gear_grid = gear[np.clip(np.searchsorted(d, g, side="right") - 1, 0, len(gear) - 1)]
    scalars = [thr.mean(), (thr > 98).mean(), brk.mean(),
               np.abs(np.diff(gear)).sum(), np.std(np.diff(thr))]
    out = np.concatenate([sp, thr, brk, gear_grid, scalars])
    return None if np.isnan(out).any() else out


DRS_OPEN = 10             # FastF1-DRS-Codes: 0/1 aus, 8 möglich, 10/12/14 offen


def drs_open_share(car: pd.DataFrame) -> float:
    """Anteil der Rundendistanz mit offenem DRS (NaN, wenn die Spalte fehlt)."""
    if "DRS" not in car or len(car) < 2:
        return np.nan
    d = car["Distance"].to_numpy(dtype=float)
    if not d[-1] > 0:
        return np.nan
    d = d / d[-1]
    g = np.linspace(0, 1, RASTERPUNKTE)
    drs = car["DRS"].to_numpy(dtype=float)
    on = drs[np.clip(np.searchsorted(d, g, side="right") - 1, 0, len(drs) - 1)] >= DRS_OPEN
    return float(on.mean())


def lap_timing(lap: pd.Series) -> list[float]:
    """Sektorzeiten [s] und Speed-Traps [km/h] einer Runde, fehlende Werte als NaN (Reihenfolge ZEITMESSUNG_SPALTEN)."""
    out = []
    for col in ("Sector1Time", "Sector2Time", "Sector3Time"):
        v = lap.get(col)
        out.append(v.total_seconds() if pd.notna(v) else np.nan)
    for col in ("SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"):
        v = lap.get(col)
        out.append(float(v) if pd.notna(v) else np.nan)
    return out


def thin_laps(df: pd.DataFrame, max_laps: int = HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN) -> pd.DataFrame:
    """Höchstens max_laps gleichmäßig verteilte Runden eines Fahrers (Spalte lap_number)."""
    df = df.sort_values("lap_number")
    if len(df) <= max_laps:
        return df
    idx = np.linspace(0, len(df) - 1, max_laps).astype(int)
    return df.iloc[idx]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=list(BESCHREIBENDE_SPALTEN) + merkmalsspalten())


def gap_ahead(laps: pd.DataFrame) -> pd.Series:
    """Je Runde: Sekunden seit ein anderes Auto zuletzt die Ziellinie überquert hat (Rundenende),
    gemessen am Start dieser Runde. NaN, wenn vorher kein anderes Auto eine Runde beendet hat.

    Gemessen wird nur an der Ziellinie, nicht über die ganze Runde. Überrundete Autos zählen als Vordermann
    (ihre Luft stört genauso). Runden ohne Endzeit (Time fehlt) fehlen als Vordermann; der Abstand wird dann
    überschätzt. Runden mit Boxenstopp zählen mit ihrer Endzeit ebenfalls als Vordermann."""
    end = laps["Time"].dt.total_seconds().to_numpy()
    who = laps["Driver"].to_numpy()
    ok = ~np.isnan(end)
    order = np.argsort(end[ok], kind="stable")
    t_sorted, d_sorted = end[ok][order], who[ok][order]
    start = laps["LapStartTime"].dt.total_seconds().to_numpy()
    out = np.full(len(laps), np.nan)
    for i, (s, d) in enumerate(zip(start, who)):
        if np.isnan(s):
            continue
        j = np.searchsorted(t_sorted, s, side="right") - 1
        while j >= 0 and d_sorted[j] == d:
            j -= 1
        if j >= 0:
            out[i] = s - t_sorted[j]
    return pd.Series(out, index=laps.index)


def race_gaps(year: int, round_number: int, session: str = "R") -> pd.DataFrame:
    """Abstand zum Vordermann für alle Runden einer Sitzung (ohne Telemetrie)."""
    import fastf1
    s = fastf1.get_session(year, round_number, session)
    s.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = s.laps
    return pd.DataFrame({"race_id": f"{year}-{round_number:02d}", "driver": laps["Driver"].to_numpy(),
                         "lap_number": laps["LapNumber"].to_numpy(), "gap_ahead_s": gap_ahead(laps).to_numpy()})


def extract_race(year: int, round_number: int, session: str = "R",
                 min_clean_laps: int = MIN_CLEAN_LAPS) -> pd.DataFrame:
    """Merkmale einer Sitzung (Standard: Rennen). FastF1-Cache muss vom Aufrufer aktiviert sein."""
    import fastf1
    s = fastf1.get_session(year, round_number, session)
    s.load(laps=True, telemetry=True, weather=False, messages=False)
    laps = s.laps.pick_wo_box().pick_track_status("1").pick_quicklaps(SCHNELLE_RUNDE_FAKTOR)
    if len(laps) < min_clean_laps:
        return _empty()
    teams = s.results.set_index("Abbreviation")["TeamName"].to_dict()
    event = str(s.event["EventName"])
    race_id = f"{year}-{round_number:02d}"
    rows = []
    for drv, g in laps.groupby("Driver"):
        g = g.assign(lap_number=g["LapNumber"])
        g = thin_laps(g)
        for i in range(len(g)):
            lap = g.iloc[i]
            try:
                car = lap.get_car_data().add_distance()
                feats = lap_features(car)
            except Exception:
                continue
            if feats is None:
                continue
            lt = lap["LapTime"]
            rows.append([race_id, year, round_number, event, drv, teams.get(drv, "?"),
                         int(lap["LapNumber"]), lt.total_seconds() if pd.notna(lt) else np.nan,
                         lap["Compound"], lap["TyreLife"], lap["Stint"], *lap_timing(lap),
                         drs_open_share(car), *feats])
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=list(BESCHREIBENDE_SPALTEN) + merkmalsspalten())
    return out.astype({c: "float32" for c in merkmalsspalten()})       # halbiert die Dateigröße


def rounds_for_year(year: int) -> list[tuple[int, str]]:
    """(Rundennummer, Eventname) aller bereits gefahrenen Rennen des Jahres."""
    import fastf1
    sched = fastf1.get_event_schedule(year, include_testing=False)
    past = sched[pd.to_datetime(sched["EventDate"]) < pd.Timestamp.now()]
    return [(int(r.RoundNumber), str(r.EventName)) for r in past.itertuples()]


def _clear_year_cache(cache_dir: Path, year: int) -> None:
    ydir = Path(cache_dir) / str(year)
    if ydir.is_dir():
        for child in ydir.iterdir():
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink()


def _is_rate_limit(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return "ratelimit" in text or "rate limit" in text or "calls/h" in text or "429" in text


def _with_rate_limit_retry(fn, *args):
    """fn(*args) aufrufen, bei Rate-Limit warten und wiederholen."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return fn(*args)
        except Exception as e:
            if _is_rate_limit(e) and attempt < RATE_LIMIT_RETRIES:
                print(f"Rate-Limit, warte {RATE_LIMIT_WAIT}s (Versuch {attempt + 1})", flush=True)
                time.sleep(RATE_LIMIT_WAIT)
                continue
            raise


def run_extraction(years=SAISONS, out_dir=MERKMALSORDNER, cache_dir=FASTF1_ZWISCHENSPEICHER, force=False,
                   rounds_fn=rounds_for_year, extract_fn=extract_race) -> pd.DataFrame:
    """Alle Rennen der Jahre extrahieren. Protokolltabelle: year, round, event, status, rows, message."""
    import fastf1
    out_dir, cache_dir = Path(out_dir), Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    log = []

    def note(year, rnd, event, status, n=0, msg=""):
        log.append(dict(year=year, round=rnd, event=event, status=status, rows=n, message=msg))
        print(f"{year} R{rnd:02d} {event}: {status} {n} {msg}", flush=True)

    for year in years:
        try:
            rounds = _with_rate_limit_retry(rounds_fn, year)
        except Exception as e:
            note(year, 0, "Rennkalender", "error", 0, f"{type(e).__name__}: {e}"[:300])
            continue
        for rnd, event in rounds:
            target = out_dir / f"{year}_{rnd:02d}.parquet"
            if target.exists() and not force:
                note(year, rnd, event, "skipped_exists")
                continue
            try:
                df = _with_rate_limit_retry(extract_fn, year, rnd)
                if df is None or len(df) == 0:
                    note(year, rnd, event, "empty")
                else:
                    df.to_parquet(target, index=False)
                    note(year, rnd, event, "ok", len(df))
            except Exception as e:
                note(year, rnd, event, "error", 0, f"{type(e).__name__}: {e}"[:300])
            finally:
                _clear_year_cache(cache_dir, year)
    return pd.DataFrame(log, columns=["year", "round", "event", "status", "rows", "message"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FastF1-Rundenmerkmale extrahieren")
    ap.add_argument("--years", nargs="+", type=int, default=list(SAISONS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--session", default="R", choices=["R", "Q"], help="R (Rennen) oder Q (Qualifying)")
    ap.add_argument("--gaps", action="store_true", help="nur Abstand zum Vordermann je Runde (ohne Telemetrie)")
    ap.add_argument("--out-dir", type=Path, default=MERKMALSORDNER)
    ap.add_argument("--log", type=Path, default=DATENORDNER / "extraction_log.csv")
    args = ap.parse_args(argv)
    import fastf1
    fastf1.set_log_level("WARNING")
    if args.gaps:
        fn = functools.partial(race_gaps, session=args.session)
    else:
        min_laps = MIN_CLEAN_LAPS if args.session == "R" else MIN_CLEAN_LAPS_QUALI
        fn = functools.partial(extract_race, session=args.session, min_clean_laps=min_laps)
    log = run_extraction(args.years, out_dir=args.out_dir, extract_fn=fn, force=args.force)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(args.log, index=False)
    print(log["status"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
