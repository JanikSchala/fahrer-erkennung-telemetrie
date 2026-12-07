"""Rundenmerkmale aus FastF1 ziehen, Rennen für Rennen.

Aufruf (Beispiel): python -m src.extraktion --jahre 2022 2023 2024 2025
"""
import argparse
import functools
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.konstanten import (BESCHREIBENDE_SPALTEN, DATENORDNER, FASTF1_ZWISCHENSPEICHER,
                            HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN, MERKMALSORDNER, RASTERPUNKTE, SAISONS,
                            SCHNELLE_RUNDE_FAKTOR, merkmalsspalten)

MINDEST_MESSPUNKTE = 200                 # Runden mit weniger Messpunkten sind unbrauchbar
MINDEST_SAUBERE_RUNDEN_RENNEN = 100      # Rennen mit weniger sauberen Runden bleiben leer
MINDEST_SAUBERE_RUNDEN_QUALIFYING = 20   # im Qualifying fährt jeder Fahrer nur wenige schnelle Runden
WARTEZEIT_BEI_ABRUFGRENZE = 600          # Sekunden; FastF1 erlaubt 500 Abrufe pro Stunde
VERSUCHE_BEI_ABRUFGRENZE = 8


def rundenmerkmale(autodaten: pd.DataFrame) -> np.ndarray | None:
    """Die 1605 Merkmale einer Runde oder None, wenn die Runde unbrauchbar ist.

    Geschwindigkeit, Gas, Bremse und Gang werden auf RASTERPUNKTE gleich weit entfernte Stellen der Runde
    gelegt; dazu kommen fünf Kennzahlen der ganzen Runde (Reihenfolge wie KENNZAHLEN).
    """
    if len(autodaten) < MINDEST_MESSPUNKTE:
        return None
    rohdaten = autodaten[["Distance", "Speed", "Throttle", "Brake", "nGear"]].to_numpy(dtype=float)
    if np.isnan(rohdaten).any():      # fehlende Werte in den Rohdaten, auch zwischen den Rasterpunkten
        return None
    strecke = autodaten["Distance"].to_numpy(dtype=float)
    if not strecke[-1] > 0:
        return None
    strecke = strecke / strecke[-1]
    raster = np.linspace(0, 1, RASTERPUNKTE)
    geschwindigkeit = np.interp(raster, strecke, autodaten["Speed"].to_numpy(dtype=float))
    gas = np.interp(raster, strecke, autodaten["Throttle"].to_numpy(dtype=float))
    bremse = np.interp(raster, strecke, autodaten["Brake"].astype(float).to_numpy())
    gang = autodaten["nGear"].to_numpy(dtype=float)
    # Der Gang ist eine Stufe: Es zählt der zuletzt gemessene Gang, zwischen 3 und 4 wird nicht gemittelt.
    gang_im_raster = gang[np.clip(np.searchsorted(strecke, raster, side="right") - 1, 0, len(gang) - 1)]
    kennzahlen = [gas.mean(), (gas > 98).mean(), bremse.mean(),
                  np.abs(np.diff(gang)).sum(), np.std(np.diff(gas))]
    merkmale = np.concatenate([geschwindigkeit, gas, bremse, gang_im_raster, kennzahlen])
    return None if np.isnan(merkmale).any() else merkmale


DRS_OFFEN_AB_CODE = 10    # DRS-Codes in FastF1: 0 und 1 zu, 8 möglich, 10, 12 und 14 offen


def anteil_drs_offen(autodaten: pd.DataFrame) -> float:
    """Anteil der Rundendistanz, auf dem das DRS offen ist (NaN, wenn die Spalte fehlt)."""
    if "DRS" not in autodaten or len(autodaten) < 2:
        return np.nan
    strecke = autodaten["Distance"].to_numpy(dtype=float)
    if not strecke[-1] > 0:
        return np.nan
    strecke = strecke / strecke[-1]
    raster = np.linspace(0, 1, RASTERPUNKTE)
    drs = autodaten["DRS"].to_numpy(dtype=float)
    offen = drs[np.clip(np.searchsorted(strecke, raster, side="right") - 1, 0, len(drs) - 1)] >= DRS_OFFEN_AB_CODE
    return float(offen.mean())


def sektorzeiten_und_speedtraps(runde: pd.Series) -> list[float]:
    """Sektorzeiten in Sekunden und Speed-Traps in km/h einer Runde, in der Reihenfolge von ZEITMESSUNG_SPALTEN.
    Fehlende Werte werden NaN."""
    werte = []
    for spalte in ("Sector1Time", "Sector2Time", "Sector3Time"):
        wert = runde.get(spalte)
        werte.append(wert.total_seconds() if pd.notna(wert) else np.nan)
    for spalte in ("SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"):
        wert = runde.get(spalte)
        werte.append(float(wert) if pd.notna(wert) else np.nan)
    return werte


def runden_gleichmaessig_ausduennen(runden: pd.DataFrame,
                                    hoechstens: int = HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN) -> pd.DataFrame:
    """Höchstens `hoechstens` Runden eines Fahrers, gleichmäßig über das Rennen verteilt (Spalte lap_number)."""
    runden = runden.sort_values("lap_number")
    if len(runden) <= hoechstens:
        return runden
    positionen = np.linspace(0, len(runden) - 1, hoechstens).astype(int)
    return runden.iloc[positionen]


def _leere_tabelle() -> pd.DataFrame:
    return pd.DataFrame(columns=list(BESCHREIBENDE_SPALTEN) + merkmalsspalten())


def abstand_zum_vordermann(runden: pd.DataFrame) -> pd.Series:
    """Je Runde: Sekunden seit ein anderes Auto zuletzt die Ziellinie überquert hat (Rundenende),
    gemessen am Start dieser Runde. NaN, wenn vorher kein anderes Auto eine Runde beendet hat.

    Gemessen wird nur an der Ziellinie, nicht über die ganze Runde. Überrundete Autos zählen als Vordermann
    (ihre Luft stört genauso). Runden ohne Endzeit (Time fehlt) fehlen als Vordermann; der Abstand wird dann
    überschätzt. Runden mit Boxenstopp zählen mit ihrer Endzeit ebenfalls als Vordermann."""
    rundenende = runden["Time"].dt.total_seconds().to_numpy()
    fahrer = runden["Driver"].to_numpy()
    mit_endzeit = ~np.isnan(rundenende)
    reihenfolge = np.argsort(rundenende[mit_endzeit], kind="stable")
    enden_sortiert = rundenende[mit_endzeit][reihenfolge]
    fahrer_sortiert = fahrer[mit_endzeit][reihenfolge]
    rundenstart = runden["LapStartTime"].dt.total_seconds().to_numpy()
    abstaende = np.full(len(runden), np.nan)
    for i, (start, eigener_fahrer) in enumerate(zip(rundenstart, fahrer)):
        if np.isnan(start):
            continue
        j = np.searchsorted(enden_sortiert, start, side="right") - 1
        while j >= 0 and fahrer_sortiert[j] == eigener_fahrer:     # eigene Überquerungen zählen nicht
            j -= 1
        if j >= 0:
            abstaende[i] = start - enden_sortiert[j]
    return pd.Series(abstaende, index=runden.index)


def abstaende_einer_sitzung(jahr: int, rennnummer: int, sitzung: str = "R") -> pd.DataFrame:
    """Abstand zum Vordermann für alle Runden einer Sitzung (ohne Telemetrie)."""
    import fastf1
    fastf1_sitzung = fastf1.get_session(jahr, rennnummer, sitzung)
    fastf1_sitzung.load(laps=True, telemetry=False, weather=False, messages=False)
    runden = fastf1_sitzung.laps
    return pd.DataFrame({"race_id": f"{jahr}-{rennnummer:02d}", "driver": runden["Driver"].to_numpy(),
                         "lap_number": runden["LapNumber"].to_numpy(),
                         "gap_ahead_s": abstand_zum_vordermann(runden).to_numpy()})


def sitzung_extrahieren(jahr: int, rennnummer: int, sitzung: str = "R",
                        mindest_saubere_runden: int = MINDEST_SAUBERE_RUNDEN_RENNEN) -> pd.DataFrame:
    """Merkmale aller sauberen Runden einer Sitzung (Standard: Rennen).
    Den FastF1-Zwischenspeicher muss der Aufrufer vorher einschalten."""
    import fastf1
    fastf1_sitzung = fastf1.get_session(jahr, rennnummer, sitzung)
    fastf1_sitzung.load(laps=True, telemetry=True, weather=False, messages=False)
    saubere_runden = (fastf1_sitzung.laps.pick_wo_box().pick_track_status("1")
                      .pick_quicklaps(SCHNELLE_RUNDE_FAKTOR))
    if len(saubere_runden) < mindest_saubere_runden:
        return _leere_tabelle()
    team_je_fahrer = fastf1_sitzung.results.set_index("Abbreviation")["TeamName"].to_dict()
    veranstaltung = str(fastf1_sitzung.event["EventName"])
    rennen = f"{jahr}-{rennnummer:02d}"
    zeilen = []
    for fahrer, runden_des_fahrers in saubere_runden.groupby("Driver"):
        runden_des_fahrers = runden_des_fahrers.assign(lap_number=runden_des_fahrers["LapNumber"])
        runden_des_fahrers = runden_gleichmaessig_ausduennen(runden_des_fahrers)
        for i in range(len(runden_des_fahrers)):
            runde = runden_des_fahrers.iloc[i]
            try:
                autodaten = runde.get_car_data().add_distance()
                merkmale = rundenmerkmale(autodaten)
            except Exception:
                continue
            if merkmale is None:
                continue
            rundenzeit = runde["LapTime"]
            zeilen.append([rennen, jahr, rennnummer, veranstaltung, fahrer, team_je_fahrer.get(fahrer, "?"),
                           int(runde["LapNumber"]), rundenzeit.total_seconds() if pd.notna(rundenzeit) else np.nan,
                           runde["Compound"], runde["TyreLife"], runde["Stint"], *sektorzeiten_und_speedtraps(runde),
                           anteil_drs_offen(autodaten), *merkmale])
    if not zeilen:
        return _leere_tabelle()
    tabelle = pd.DataFrame(zeilen, columns=list(BESCHREIBENDE_SPALTEN) + merkmalsspalten())
    return tabelle.astype({spalte: "float32" for spalte in merkmalsspalten()})   # halbiert die Dateigröße


def rennen_des_jahres(jahr: int) -> list[tuple[int, str]]:
    """(Rennnummer, Name der Veranstaltung) aller Rennen des Jahres, die schon gefahren sind."""
    import fastf1
    kalender = fastf1.get_event_schedule(jahr, include_testing=False)
    vorbei = kalender[pd.to_datetime(kalender["EventDate"]) < pd.Timestamp.now()]
    return [(int(zeile.RoundNumber), str(zeile.EventName)) for zeile in vorbei.itertuples()]


def _zwischenspeicher_des_jahres_leeren(zwischenspeicher: Path, jahr: int) -> None:
    ordner = Path(zwischenspeicher) / str(jahr)
    if ordner.is_dir():
        for eintrag in ordner.iterdir():
            shutil.rmtree(eintrag, ignore_errors=True) if eintrag.is_dir() else eintrag.unlink()


def _ist_abrufgrenze(fehler: Exception) -> bool:
    text = f"{type(fehler).__name__} {fehler}".lower()
    return "ratelimit" in text or "rate limit" in text or "calls/h" in text or "429" in text


def _mit_wiederholung_bei_abrufgrenze(funktion, *argumente):
    """funktion(*argumente) aufrufen; stößt FastF1 an die Abrufgrenze, warten und wiederholen."""
    for versuch in range(VERSUCHE_BEI_ABRUFGRENZE + 1):
        try:
            return funktion(*argumente)
        except Exception as fehler:
            if _ist_abrufgrenze(fehler) and versuch < VERSUCHE_BEI_ABRUFGRENZE:
                print(f"Abrufgrenze erreicht, warte {WARTEZEIT_BEI_ABRUFGRENZE}s (Versuch {versuch + 1})",
                      flush=True)
                time.sleep(WARTEZEIT_BEI_ABRUFGRENZE)
                continue
            raise


def alle_rennen_extrahieren(jahre=SAISONS, zielordner=MERKMALSORDNER, zwischenspeicher=FASTF1_ZWISCHENSPEICHER,
                            neu_laden=False, rennen_funktion=rennen_des_jahres,
                            extraktions_funktion=sitzung_extrahieren) -> pd.DataFrame:
    """Alle Rennen der Jahre extrahieren, je Rennen eine Parquet-Datei.
    Gibt das Protokoll zurück (Spalten year, round, event, status, rows, message)."""
    import fastf1
    zielordner, zwischenspeicher = Path(zielordner), Path(zwischenspeicher)
    zielordner.mkdir(parents=True, exist_ok=True)
    zwischenspeicher.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(zwischenspeicher))
    protokoll = []

    def notieren(jahr, rennnummer, veranstaltung, status, anzahl_zeilen=0, nachricht=""):
        protokoll.append(dict(year=jahr, round=rennnummer, event=veranstaltung, status=status,
                              rows=anzahl_zeilen, message=nachricht))
        print(f"{jahr} R{rennnummer:02d} {veranstaltung}: {status} {anzahl_zeilen} {nachricht}", flush=True)

    for jahr in jahre:
        try:
            rennen = _mit_wiederholung_bei_abrufgrenze(rennen_funktion, jahr)
        except Exception as fehler:
            notieren(jahr, 0, "Rennkalender", "error", 0, f"{type(fehler).__name__}: {fehler}"[:300])
            continue
        for rennnummer, veranstaltung in rennen:
            zieldatei = zielordner / f"{jahr}_{rennnummer:02d}.parquet"
            if zieldatei.exists() and not neu_laden:
                notieren(jahr, rennnummer, veranstaltung, "skipped_exists")
                continue
            try:
                tabelle = _mit_wiederholung_bei_abrufgrenze(extraktions_funktion, jahr, rennnummer)
                if tabelle is None or len(tabelle) == 0:
                    notieren(jahr, rennnummer, veranstaltung, "empty")
                else:
                    tabelle.to_parquet(zieldatei, index=False)
                    notieren(jahr, rennnummer, veranstaltung, "ok", len(tabelle))
            except Exception as fehler:
                notieren(jahr, rennnummer, veranstaltung, "error", 0, f"{type(fehler).__name__}: {fehler}"[:300])
            finally:
                _zwischenspeicher_des_jahres_leeren(zwischenspeicher, jahr)
    return pd.DataFrame(protokoll, columns=["year", "round", "event", "status", "rows", "message"])


def main(argumente=None) -> int:
    parser = argparse.ArgumentParser(description="Rundenmerkmale aus FastF1 extrahieren")
    parser.add_argument("--jahre", nargs="+", type=int, default=list(SAISONS))
    parser.add_argument("--neu-laden", action="store_true", help="vorhandene Dateien neu laden")
    parser.add_argument("--sitzung", default="R", choices=["R", "Q"], help="R (Rennen) oder Q (Qualifying)")
    parser.add_argument("--abstaende", action="store_true",
                        help="nur den Abstand zum Vordermann je Runde laden (ohne Telemetrie)")
    parser.add_argument("--zielordner", type=Path, default=MERKMALSORDNER)
    parser.add_argument("--protokoll", type=Path, default=DATENORDNER / "extraction_log.csv")
    eingaben = parser.parse_args(argumente)
    import fastf1
    fastf1.set_log_level("WARNING")
    if eingaben.abstaende:
        funktion = functools.partial(abstaende_einer_sitzung, sitzung=eingaben.sitzung)
    else:
        mindestrunden = (MINDEST_SAUBERE_RUNDEN_RENNEN if eingaben.sitzung == "R"
                         else MINDEST_SAUBERE_RUNDEN_QUALIFYING)
        funktion = functools.partial(sitzung_extrahieren, sitzung=eingaben.sitzung,
                                     mindest_saubere_runden=mindestrunden)
    protokoll = alle_rennen_extrahieren(eingaben.jahre, zielordner=eingaben.zielordner,
                                        extraktions_funktion=funktion, neu_laden=eingaben.neu_laden)
    eingaben.protokoll.parent.mkdir(parents=True, exist_ok=True)
    protokoll.to_csv(eingaben.protokoll, index=False)
    print(protokoll["status"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
