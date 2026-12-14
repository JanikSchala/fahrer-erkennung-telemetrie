"""Rang der Fahrer (Endstand der Fahrerwertung) und die Gruppen Top 4 / Top 10 / Rest für die Farben der Abbildungen.

Notebook 02 schreibt data/fahrer_rang.csv; src.abbildungen.fahrer_farben liest sie.
"""
from pathlib import Path

import pandas as pd

from src.konstanten import DATENORDNER

RANGDATEI = DATENORDNER / "fahrer_rang.csv"
GRUPPEN = {"Top 4": 4, "Top 10": 10, "Rest": None}      # letzter Platz der Gruppe in der Rangliste


def endstaende_laden(jahre=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Endstand der Fahrerwertung je Saison (Spalten driver, year, position); braucht Internet (Ergast über FastF1)."""
    from fastf1.ergast import Ergast
    zeilen = []
    for jahr in jahre:
        stand = Ergast().get_driver_standings(season=jahr).content[0]
        zeilen.append(stand.assign(year=jahr).rename(columns={"driverCode": "driver"})[["driver", "year", "position"]])
    return pd.concat(zeilen, ignore_index=True)


def fahrer_rang_berechnen(endstaende: pd.DataFrame) -> pd.DataFrame:
    """Mittlerer Endstand über die Saisons, in denen der Fahrer fuhr, und die Gruppe nach dem Platz in dieser Rangliste
    (Gleichstand an einer Grenze: beide in die bessere Gruppe); nach Rang sortiert."""
    tabelle = (endstaende.groupby("driver")["position"].mean().rename("mittlerer_rang").reset_index()
               .sort_values(["mittlerer_rang", "driver"]).reset_index(drop=True))

    def gruppe(platz: float) -> str:
        return next(name for name, grenze in GRUPPEN.items() if grenze is None or platz <= grenze)
    tabelle["gruppe"] = tabelle["mittlerer_rang"].rank(method="min").map(gruppe)
    return tabelle


def fahrer_rang_laden(pfad: Path = RANGDATEI) -> pd.DataFrame:
    if not Path(pfad).exists():
        raise FileNotFoundError(f"{pfad} fehlt: Notebook 02_aufbereitung ausführen, es schreibt die Rangtabelle.")
    return pd.read_csv(pfad)
