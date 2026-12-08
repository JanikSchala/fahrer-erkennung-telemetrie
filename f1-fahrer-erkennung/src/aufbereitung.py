"""Merkmale laden und für die Modelle aufbereiten."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.konstanten import (KANAELE, KONTROLL_SPALTEN, MERKMALSORDNER, MINDESTRUNDEN_JE_FAHRER, MINDESTSAISONS,
                            PROBELAUF_JEDE_RUNDE, RASTERPUNKTE, REIFENMISCHUNGEN, einheitlicher_teamname,
                            merkmalsspalten, probelauf, rundenschwelle)


def rasterpunkte_von(runden: pd.DataFrame) -> int:
    """Rasterpunkte je Kanal in dieser Tabelle (400 nach der Extraktion, weniger nach raster_vergroebern)."""
    return sum(1 for spalte in runden.columns if spalte.startswith("speed_") and spalte[6:].isdigit())


def raster_vergroebern(runden: pd.DataFrame, rasterpunkte: int) -> pd.DataFrame:
    """Raster vergröbern: Mittel über Blöcke benachbarter Punkte. Beim Gang zählt der erste Wert des Blocks,
    weil der Gang eine Stufe ist."""
    alte_punkte = rasterpunkte_von(runden)
    if alte_punkte % rasterpunkte:
        raise ValueError(f"{alte_punkte} Punkte lassen sich nicht in {rasterpunkte} gleich große Blöcke teilen")
    blockgroesse = alte_punkte // rasterpunkte
    neue_spalten = {}
    for kanal in KANAELE:
        werte = (runden[[f"{kanal}_{punkt:03d}" for punkt in range(alte_punkte)]].to_numpy(dtype=float)
                 .reshape(len(runden), rasterpunkte, blockgroesse))
        blockwerte = werte[:, :, 0] if kanal == "gear" else werte.mean(axis=2)
        for punkt in range(rasterpunkte):
            neue_spalten[f"{kanal}_{punkt:03d}"] = blockwerte[:, punkt]
    alte_kanalspalten = [f"{kanal}_{punkt:03d}" for kanal in KANAELE for punkt in range(alte_punkte)]
    uebrige = runden.drop(columns=alte_kanalspalten)
    beschreibend = [spalte for spalte in uebrige.columns if spalte not in merkmalsspalten(rasterpunkte)]
    ergebnis = pd.concat([uebrige[beschreibend], pd.DataFrame(neue_spalten, index=runden.index)], axis=1)
    kennzahlen = [spalte for spalte in uebrige.columns if spalte not in beschreibend]
    return pd.concat([ergebnis, uebrige[kennzahlen]], axis=1)


def merkmale_laden(ordner: Path = MERKMALSORDNER) -> pd.DataFrame:
    """Alle Parquet-Dateien eines Ordners als eine Tabelle. Die Spalte team bekommt den heutigen Teamnamen,
    der ursprüngliche Name steht in team_raw. Im Probelauf nur jede 5. Runde je Rennen und Fahrer."""
    dateien = sorted(Path(ordner).glob("*.parquet"))
    if not dateien:
        raise FileNotFoundError(f"keine Parquet-Dateien in {ordner}")
    runden = pd.concat((pd.read_parquet(datei) for datei in dateien), ignore_index=True)
    runden["team_raw"] = runden["team"]
    runden["team"] = runden["team"].map(einheitlicher_teamname)
    runden = runden.sort_values(["race_id", "driver", "lap_number"]).reset_index(drop=True)
    return fuer_probelauf_ausduennen(runden) if probelauf() else runden


def fuer_probelauf_ausduennen(runden: pd.DataFrame, jede: int = PROBELAUF_JEDE_RUNDE) -> pd.DataFrame:
    """Jede `jede`-te Runde je Rennen und Fahrer behalten (die erste, sechste, …)."""
    return runden[runden.groupby(["race_id", "driver"]).cumcount() % jede == 0].reset_index(drop=True)


def rennmittel_abziehen(runden: pd.DataFrame) -> pd.DataFrame:
    """Je Rennen das mittlere Profil aller Runden abziehen. Übrig bleibt die Abweichung vom Rennen, nicht
    die Strecke."""
    ergebnis = runden.copy()
    spalten = merkmalsspalten(rasterpunkte_von(runden))
    ergebnis[spalten] = ergebnis[spalten].astype(float) - ergebnis.groupby("race_id")[spalten].transform("mean")
    return ergebnis


def teammittel_abziehen(runden: pd.DataFrame, teams_mit_einem_fahrer_entfernen: bool = True) -> pd.DataFrame:
    """Je Rennen und Team das mittlere Profil aller Runden des Teams abziehen, also das Auto herausrechnen.

    Gemittelt wird ungewichtet über Runden, ohne Fahrernamen. Übrig bleibt, wie sich ein Fahrer von seinem
    Teamkollegen unterscheidet. Teams mit nur einem Fahrer im Rennen werden entfernt, weil dort vom Fahrer
    nichts übrig bliebe. Die Spalte team_n_drivers sagt, wie viele Fahrer des Teams im Rennen gewertet sind.
    """
    gruppen = [runden["race_id"], runden["team"]]
    fahrer_im_team = runden.groupby(gruppen)["driver"].transform("nunique").rename("team_n_drivers")
    ergebnis = pd.concat([runden, fahrer_im_team], axis=1)
    if teams_mit_einem_fahrer_entfernen:
        ergebnis = ergebnis[ergebnis["team_n_drivers"] >= 2].copy()
    spalten = merkmalsspalten(rasterpunkte_von(ergebnis))
    ergebnis[spalten] = (ergebnis[spalten].astype(float)
                         - ergebnis.groupby(["race_id", "team"])[spalten].transform("mean"))
    return ergebnis


def teamrelative_merkmale(runden: pd.DataFrame, fahrer) -> pd.DataFrame:
    """Teamrelative Merkmale für die angegebenen Fahrer. Das Teammittel wird über alle Fahrer des Teams im
    Rennen abgezogen (auch mit einem Teamkollegen, der selbst nicht geeignet ist); erst danach wird gefiltert."""
    ergebnis = teammittel_abziehen(runden)
    return ergebnis[ergebnis["driver"].isin(set(fahrer))].reset_index(drop=True)


def rennverlauf_abziehen(runden: pd.DataFrame) -> pd.DataFrame:
    """Je Rennen eine Gerade über die Rundennummer abziehen: das Rennmittel und den Kraftstoff-Trend.

    Für jedes Rennen und jedes Merkmal wird merkmal = a + b * rundennummer nach kleinsten Quadraten angepasst
    und abgezogen. Wie beim Rennmittel fließt nur das Rennen ein, nie der Fahrer.
    """
    ergebnis = runden.copy()
    spalten = merkmalsspalten(rasterpunkte_von(runden))
    werte = ergebnis[spalten].to_numpy(dtype=float)
    rundennummer = ergebnis["lap_number"].to_numpy(dtype=float)
    rest = np.empty_like(werte)
    for zeilen in ergebnis.groupby("race_id").indices.values():
        gerade = np.column_stack([np.ones(len(zeilen)), rundennummer[zeilen]])
        koeffizienten, *_ = np.linalg.lstsq(gerade, werte[zeilen], rcond=None)
        rest[zeilen] = werte[zeilen] - gerade @ koeffizienten
    ergebnis[spalten] = rest
    return ergebnis


def _uebersicht_je_fahrer(runden: pd.DataFrame) -> pd.DataFrame:
    return (runden.groupby("driver")
                  .agg(laps=("race_id", "size"), seasons=("year", "nunique"), races=("race_id", "nunique"),
                       teams=("team", lambda teams: ", ".join(sorted(teams.unique()))))
                  .reset_index())


def geeignete_fahrer(runden: pd.DataFrame, mindestrunden: int = MINDESTRUNDEN_JE_FAHRER,
                     mindestsaisons: int = MINDESTSAISONS) -> list[str]:
    """Fahrer mit mindestens `mindestrunden` Runden (im Probelauf ein Fünftel) aus mindestens `mindestsaisons`
    Saisons, sortiert."""
    uebersicht = _uebersicht_je_fahrer(runden)
    genug = (uebersicht["laps"] >= rundenschwelle(mindestrunden)) & (uebersicht["seasons"] >= mindestsaisons)
    return sorted(uebersicht.loc[genug, "driver"])


def merkmalsmatrix(runden: pd.DataFrame, kanaele: tuple[str, ...] | None = None) -> np.ndarray:
    """Die Telemetrie-Merkmale als Zahlenmatrix (Runden mal 1605 beim vollen Raster).

    `kanaele` wählt einzelne Kanäle aus, z. B. ("speed", "throttle"); dann nur deren Rasterpunkte, ohne
    die Kennzahlen.
    """
    if kanaele is None:
        return runden[merkmalsspalten(rasterpunkte_von(runden))].to_numpy(dtype=float)
    rasterpunkte = rasterpunkte_von(runden)
    return runden[[f"{kanal}_{punkt:03d}" for kanal in kanaele for punkt in range(rasterpunkte)]].to_numpy(dtype=float)


def kontrollmatrix(runden: pd.DataFrame) -> np.ndarray:
    """Merkmale für das Kontrollmodell: Reifenmischung (je Mischung eine 0/1-Spalte), Reifenalter, Rundennummer,
    Sektorzeiten, Speed-Traps und DRS-Anteil.

    Sektorzeiten, Speed-Traps und DRS-Anteil werden relativ zum Rennmittel genommen, sonst lernt das
    Kontrollmodell die Strecke. Fehlende Werte werden mit 0 gefüllt, also mit dem Rennmittel.
    """
    # FastF1 liefert fehlende Mischungen teils als Text "None" statt als NaN.
    mischung = runden["compound"].fillna("UNKNOWN").astype(str).str.upper()
    mischung = mischung.where(mischung.isin(REIFENMISCHUNGEN), "UNKNOWN")    # auch "None", "nan", "TEST_UNKNOWN"
    mischung_spalten = pd.get_dummies(pd.Categorical(mischung, categories=REIFENMISCHUNGEN), dtype=float)
    reifen_und_runde = runden[["tyre_life", "lap_number"]].astype(float)
    reifen_und_runde = reifen_und_runde.fillna(reifen_und_runde.median())
    zeitmessung = runden[list(KONTROLL_SPALTEN)].astype(float)
    zeitmessung = (zeitmessung - zeitmessung.groupby(runden["race_id"]).transform("mean")).fillna(0.0)
    return np.hstack([mischung_spalten.to_numpy(), reifen_und_runde.to_numpy(), zeitmessung.to_numpy()])


def datenuebersicht(runden: pd.DataFrame, mindestrunden: int = MINDESTRUNDEN_JE_FAHRER) -> dict[str, pd.DataFrame]:
    """Tabellen laps_per_year, laps_per_team, laps_per_driver und drivers_below_min."""
    je_jahr = (runden.groupby("year")
                     .agg(laps=("race_id", "size"), races=("race_id", "nunique"), drivers=("driver", "nunique"))
                     .reset_index())
    je_team = (runden.groupby("team")
                     .agg(laps=("race_id", "size"), drivers=("driver", "nunique"), seasons=("year", "nunique"))
                     .reset_index().sort_values("laps", ascending=False, ignore_index=True))
    je_fahrer = _uebersicht_je_fahrer(runden).sort_values("laps", ascending=False, ignore_index=True)
    zu_wenige = je_fahrer[je_fahrer["laps"] < mindestrunden].reset_index(drop=True)
    return {"laps_per_year": je_jahr, "laps_per_team": je_team,
            "laps_per_driver": je_fahrer, "drivers_below_min": zu_wenige}


def _kanalspalten(kanal: str, rasterpunkte: int = RASTERPUNKTE) -> list[str]:
    return [f"{kanal}_{punkt:03d}" for punkt in range(rasterpunkte)]


def runden_mit_sensorausfall_entfernen(runden: pd.DataFrame) -> pd.DataFrame:
    """Runden mit Sensorausfall entfernen: Bremse über mehr als die halbe Runde oder kein einziger Gangwechsel."""
    ausfall = (runden["brk_mean"] > 0.5) | (runden["gear_changes"] == 0)
    return runden[~ausfall].reset_index(drop=True)


def gas_normieren(runden: pd.DataFrame, vollgas_quantil: float = 0.9) -> pd.DataFrame:
    """Das Gas jeder Runde auf ihr eigenes Vollgas-Niveau normieren (die Sensoren messen 98, 99 oder 100 %).

    Das Vollgas-Niveau ist das 90-%-Quantil der Gaswerte der Runde. Es wird je Runde bestimmt, damit der
    Fahrername (das, was das Modell vorhersagen soll) nicht in die Aufbereitung einfließt. Danach werden
    thr_mean, thr_full und thr_mod aus dem normierten Raster neu berechnet, genau wie in der Extraktion.
    """
    ergebnis = runden.copy()
    spalten = _kanalspalten("throttle", rasterpunkte_von(runden))
    gas = ergebnis[spalten].to_numpy(dtype=float)
    vollgas = np.quantile(gas, vollgas_quantil, axis=1)
    vollgas = np.where(vollgas > 50, vollgas, 100.0)            # Runden ohne Vollgas-Anteil nicht skalieren
    gas = np.clip(gas * (100.0 / vollgas)[:, None], 0.0, 100.0)
    ergebnis[spalten] = gas
    ergebnis["thr_mean"] = gas.mean(axis=1)
    ergebnis["thr_full"] = (gas > 98).mean(axis=1)
    ergebnis["thr_mod"] = np.std(np.diff(gas, axis=1), axis=1)
    return pd.concat([ergebnis, pd.Series(vollgas, index=ergebnis.index, name="throttle_level")], axis=1)


def unpassende_runden_entfernen(runden: pd.DataFrame, mindestkorrelation: float = 0.9) -> pd.DataFrame:
    """Runden entfernen, die nicht zum Rest des Rennens passen: Runde 1 (stehender Start) und Runden, deren
    Geschwindigkeitsprofil mit dem Rennmittel schwächer als `mindestkorrelation` zusammenhängt.

    Nutzt nur das Rennen, nicht den Fahrer. Die Korrelation steht danach in der Spalte align_corr.
    """
    geschwindigkeit = runden[_kanalspalten("speed", rasterpunkte_von(runden))].to_numpy(dtype=float)
    rennmittel = (pd.DataFrame(geschwindigkeit, index=runden.index).groupby(runden["race_id"])
                  .transform("mean").to_numpy())
    runde_zentriert = geschwindigkeit - geschwindigkeit.mean(axis=1, keepdims=True)
    mittel_zentriert = rennmittel - rennmittel.mean(axis=1, keepdims=True)
    korrelation = ((runde_zentriert * mittel_zentriert).sum(axis=1)
                   / np.sqrt((runde_zentriert * runde_zentriert).sum(axis=1)
                             * (mittel_zentriert * mittel_zentriert).sum(axis=1)))
    ergebnis = pd.concat([runden, pd.Series(korrelation, index=runden.index, name="align_corr")], axis=1)
    behalten = (ergebnis["lap_number"] > 1) & (ergebnis["align_corr"] >= mindestkorrelation)
    return ergebnis[behalten].reset_index(drop=True)


def runden_ausrichten(runden: pd.DataFrame, hoechste_verschiebung: int = 3) -> pd.DataFrame:
    """Jede Runde als Ganzes um höchstens `hoechste_verschiebung` Rasterpunkte verschieben, sodass ihr
    Geschwindigkeitsprofil am besten zum Rennmittel passt (Korrelation). Alle Kanäle werden gleich verschoben.
    Die Runde ist ein Kreis, deshalb wird zyklisch verschoben. Nutzt nur das Rennen, nie den Fahrer.
    Die Verschiebung steht danach in der Spalte align_shift."""
    ergebnis = runden.copy()
    rasterpunkte = rasterpunkte_von(runden)
    geschwindigkeit = runden[[f"speed_{punkt:03d}" for punkt in range(rasterpunkte)]].to_numpy(dtype=float)
    verschiebungen = np.zeros(len(runden), dtype=int)
    moegliche = np.arange(-hoechste_verschiebung, hoechste_verschiebung + 1)
    for zeilen in runden.groupby("race_id").indices.values():
        vorlage = geschwindigkeit[zeilen].mean(axis=0)
        vorlage = (vorlage - vorlage.mean()) / vorlage.std()
        uebereinstimmung = []
        for verschiebung in moegliche:
            verschoben = np.roll(geschwindigkeit[zeilen], verschiebung, axis=1)
            verschoben = ((verschoben - verschoben.mean(axis=1, keepdims=True))
                          / verschoben.std(axis=1, keepdims=True))
            uebereinstimmung.append(verschoben @ vorlage)
        verschiebungen[zeilen] = moegliche[np.argmax(np.array(uebereinstimmung), axis=0)]
    for kanal in KANAELE:
        spalten = [f"{kanal}_{punkt:03d}" for punkt in range(rasterpunkte)]
        werte = runden[spalten].to_numpy(dtype=float, copy=True)      # beschreibbare Kopie, auch mit Copy-on-Write
        for verschiebung in np.unique(verschiebungen[verschiebungen != 0]):
            betroffen = verschiebungen == verschiebung
            werte[betroffen] = np.roll(werte[betroffen], verschiebung, axis=1)
        ergebnis[spalten] = werte
    return pd.concat([ergebnis, pd.Series(verschiebungen, index=ergebnis.index, name="align_shift")], axis=1)


def aufbereiten(runden: pd.DataFrame, kraftstoff_trend: bool = True, ausrichten: bool = False) -> pd.DataFrame:
    """Die gesamte Aufbereitung: Runden mit Sensorausfall und unpassende Runden entfernen, das Gas je Runde
    normieren und den Streckeneffekt abziehen. Mit `kraftstoff_trend` wird auch der Trend über die Rundennummer
    abgezogen, sonst nur das Rennmittel."""
    saubere_runden = gas_normieren(unpassende_runden_entfernen(runden_mit_sensorausfall_entfernen(runden)))
    if ausrichten:                                    # Variante: Runden auf das Rennmittel ausrichten
        saubere_runden = runden_ausrichten(saubere_runden)
    return rennverlauf_abziehen(saubere_runden) if kraftstoff_trend else rennmittel_abziehen(saubere_runden)
