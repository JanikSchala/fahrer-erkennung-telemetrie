# Fahrer-Erkennung aus Telemetrie

Uni-Projekt (Maschinelles Lernen, OTH Regensburg): Kann ein Modell aus der Telemetrie einer einzelnen Formel-1-Rennrunde erkennen, welcher Fahrer sie gefahren ist, und erkennt es den Fahrer oder nur das Auto?

## Einrichten

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Daten ziehen

```bash
python -m src.extract --years 2022 2023 2024 2025
```

Der Lauf ist wieder aufnehmbar (vorhandene Dateien werden übersprungen). Ergebnis: `data/features/{jahr}_{runde}.parquet` und `data/extraction_log.csv`.

## Server

Für die schweren Läufe (Stufe B) gibt es den KIGS-Server der OTH: Zugang, Regeln und Vorgehen in [server.md](server.md).
