"""Feste Werte und Pfade, die das ganze Projekt benutzt.

Zwei Umgebungsvariablen steuern, wohin gerechnet wird (für das Bericht-Notebook und den Probelauf):
F1_ERGEBNISORDNER legt den Ergebnisordner fest (relativ zum Projektordner), F1_PROBELAUF=1 rechnet alles nur
kurz zur Probe (jede 5. Runde, eine Einstellung je Gitter, eine Epoche) und schreibt nach results/probelauf.
Der Ergebnisordner wird beim ersten Import festgelegt; die Variablen müssen also vorher gesetzt sein.
"""
import os
from pathlib import Path

SAISONS = (2022, 2023, 2024, 2025)
# Rasterpunkte je Kanal. Bei einer Runde von etwa 5 km liegt alle 13 m ein Punkt; das ist so fein wie die
# Rohdaten, die FastF1 etwa alle 240 ms liefert.
RASTERPUNKTE = 400
HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN = 22
# Eine Runde gilt als schnell, wenn sie höchstens 5 % langsamer ist als die schnellste Runde des Fahrers.
SCHNELLE_RUNDE_FAKTOR = 1.05
MINDESTRUNDEN_JE_FAHRER = 300
MINDESTSAISONS = 2
ZUFALLSSTARTWERT = 42

# Namen der Kanäle so, wie sie in den Spalten der Merkmalsdateien stehen.
KANAELE = ("speed", "throttle", "brake", "gear")
# Feste Reifenkategorien, damit Training und Test im Kontrollmodell dieselben Spalten haben.
REIFENMISCHUNGEN = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN")
# Kennzahlen der ganzen Runde: mittleres Gas, Anteil Vollgas, mittlere Bremse, Zahl der Gangwechsel,
# Unruhe am Gaspedal.
KENNZAHLEN = ("thr_mean", "thr_full", "brk_mean", "gear_changes", "thr_mod")
# Sektorzeiten und Speed-Traps zeigen vor allem das Tempo des Autos. Sie gehen nur ins Kontrollmodell,
# nie ins Fahrermodell.
ZEITMESSUNG_SPALTEN = ("sector1_s", "sector2_s", "sector3_s", "trap_i1", "trap_i2", "trap_fl", "trap_st")
# Der DRS-Anteil der Runde hängt am Abstand zum Vordermann, also an der Rennsituation. Auch er geht nur ins
# Kontrollmodell.
KONTROLL_SPALTEN = ZEITMESSUNG_SPALTEN + ("drs_open",)
BESCHREIBENDE_SPALTEN = ("race_id", "year", "round", "event", "driver", "team",
                         "lap_number", "lap_time_s", "compound", "tyre_life", "stint") + KONTROLL_SPALTEN

PROJEKTORDNER = Path(__file__).resolve().parent.parent
DATENORDNER = PROJEKTORDNER / "data"
MERKMALSORDNER = DATENORDNER / "features"
FASTF1_ZWISCHENSPEICHER = DATENORDNER / "_fastf1_cache"
AUFBEREITETE_DATEN = DATENORDNER / "prepared.parquet"
# Im Probelauf bleibt jede 5. Runde je Rennen und Fahrer; die Mindestrunden schrumpfen im selben Maß.
PROBELAUF_JEDE_RUNDE = 5


def probelauf() -> bool:
    """F1_PROBELAUF=1 (oder das ältere CNN_RAUCHTEST=1): kurzer Probelauf aller Rechnungen."""
    return os.environ.get("F1_PROBELAUF") == "1" or os.environ.get("CNN_RAUCHTEST") == "1"


def rundenschwelle(mindestrunden: int) -> int:
    """Mindestzahl an Runden; im Probelauf ein Fünftel davon (mindestens 1), weil nur jede 5. Runde bleibt."""
    return max(1, mindestrunden // PROBELAUF_JEDE_RUNDE) if probelauf() else mindestrunden


def _ergebnisordner() -> Path:
    wert = os.environ.get("F1_ERGEBNISORDNER")
    if wert:
        pfad = Path(wert)
        return pfad if pfad.is_absolute() else PROJEKTORDNER / pfad
    return PROJEKTORDNER / "results" / "probelauf" if probelauf() else PROJEKTORDNER / "results"


ERGEBNISORDNER = _ergebnisordner()
ABBILDUNGSORDNER = ERGEBNISORDNER / "figures"

# Ein neuer Name für dasselbe Team zählt nicht als Teamwechsel. Verglichen wird in Kleinbuchstaben.
# Gegen die echten Teamnamen 2022 bis 2025 geprüft (Notebook 01, Anhang).
TEAMNAMEN_VEREINHEITLICHT = {
    "alfa romeo": "Sauber",
    "alfa romeo racing": "Sauber",
    "kick sauber": "Sauber",
    "sauber": "Sauber",
    "alphatauri": "Racing Bulls",
    "scuderia alphatauri": "Racing Bulls",
    "rb": "Racing Bulls",
    "rb f1 team": "Racing Bulls",
    "visa cash app rb": "Racing Bulls",
    "racing bulls": "Racing Bulls",
    # 2018 bis 2021 (Erweiterung): frühere Namen derselben Teams
    "toro rosso": "Racing Bulls",
    "force india": "Aston Martin",
    "racing point": "Aston Martin",
    "renault": "Alpine",
}


def merkmalsspalten(rasterpunkte: int = RASTERPUNKTE) -> list[str]:
    """Namen der Merkmalsspalten: je Kanal die Rasterpunkte (speed_000 bis speed_399 …), danach die Kennzahlen."""
    spalten = [f"{kanal}_{punkt:03d}" for kanal in KANAELE for punkt in range(rasterpunkte)]
    return spalten + list(KENNZAHLEN)


def einheitlicher_teamname(name: str) -> str:
    """Heutiger Name des Teams; unbekannte Namen bleiben, wie sie sind."""
    return TEAMNAMEN_VEREINHEITLICHT.get(str(name).strip().lower(), name)
