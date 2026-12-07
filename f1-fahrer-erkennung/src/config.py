"""Konstanten und Hilfsfunktionen für das ganze Projekt."""
from pathlib import Path

SEASONS = (2022, 2023, 2024, 2025)
GRID = 400          # Rasterpunkte je Kanal; bei ~5 km Runde etwa alle 13 m (so fein wie die Rohdaten, 240 ms Takt)
MAX_LAPS_PER_DRIVER = 22
QUICKLAP_THRESHOLD = 1.05
MIN_LAPS_PER_DRIVER = 300
MIN_SEASONS = 2
SEED = 42

CHANNELS = ("speed", "throttle", "brake", "gear")
# Feste Reifenkategorien, damit Training und Test im Kontrollmodell dieselben Spalten haben.
COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN")
SCALARS = ("thr_mean", "thr_full", "brk_mean", "gear_changes", "thr_mod")
# Sektorzeiten und Speed-Traps: Tempo (vor allem Auto), nur für das Kontrollmodell, nie für das Fahrermodell.
TIMING_COLUMNS = ("sector1_s", "sector2_s", "sector3_s", "trap_i1", "trap_i2", "trap_fl", "trap_st")
# DRS-Anteil der Runde: hängt am Abstand zum Vordermann (Rennsituation), nur Kontrollmodell.
CONTROL_COLUMNS = TIMING_COLUMNS + ("drs_open",)
META_COLUMNS = ("race_id", "year", "round", "event", "driver", "team",
                "lap_number", "lap_time_s", "compound", "tyre_life", "stint") + CONTROL_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FEATURE_DIR = DATA_DIR / "features"
CACHE_DIR = DATA_DIR / "_fastf1_cache"
RESULT_DIR = ROOT / "results"
PREPARED_PATH = DATA_DIR / "prepared.parquet"
FIGURE_DIR = RESULT_DIR / "figures"

# Umbenennungen zählen nicht als Teamwechsel (klein geschrieben verglichen).
# Gegen die echten TeamName-Strings 2022 bis 2025 geprüft (Notebook 01, Anhang).
TEAM_ALIASES = {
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
    # 2018 bis 2021 (Erweiterung): Vorgänger desselben Teams
    "toro rosso": "Racing Bulls",
    "force india": "Aston Martin",
    "racing point": "Aston Martin",
    "renault": "Alpine",
}


def feature_columns(grid: int = GRID) -> list[str]:
    """Merkmalsspalten: je Kanal grid Rasterpunkte, dann die Skalare."""
    cols = [f"{ch}_{i:03d}" for ch in CHANNELS for i in range(grid)]
    return cols + list(SCALARS)


def normalize_team(name: str) -> str:
    return TEAM_ALIASES.get(str(name).strip().lower(), name)
