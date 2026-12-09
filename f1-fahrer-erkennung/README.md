# Fahrer-Erkennung aus Telemetrie

Uni-Projekt (Maschinelles Lernen, OTH Regensburg): Kann ein Modell aus der Telemetrie einer einzelnen Formel-1-Rennrunde erkennen, welcher Fahrer sie gefahren ist, und erkennt es den Fahrer oder nur das Auto?

## Einrichten

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-cnn.txt   # nur für das 1D-CNN (Tests und Serverläufe); die Notebooks brauchen es nicht
pytest -q
```

Modelle: L1- und L2-Regression, LDA, KNN, Entscheidungsbaum, Random Forest (scikit-learn) und ein 1D-CNN (Faltungsnetz, PyTorch, `src/cnn.py`) als scikit-learn-Modell. Das CNN trainiert nur auf dem Server mit GPU; torch steht deshalb in einer eigenen Datei `requirements-cnn.txt`. Die Notebooks lesen nur fertige Ergebnisse und laufen ohne torch.

## Daten ziehen

```bash
python -m src.extraktion --jahre 2022 2023 2024 2025
```

Der Lauf ist wieder aufnehmbar (vorhandene Dateien werden übersprungen). Ergebnis: `data/features/{jahr}_{runde}.parquet` und `data/extraction_log.csv`.

### Daten der Erweiterung (Notebook 08)

Die F1-Live-Timing-Seite verlangt für neue Downloads inzwischen ein F1-Konto. FastF1 liest die Zugangsdaten aus `F1_USERNAME` und `F1_PASSWORD`; sie stehen in einer eigenen Datei `~/.f1env` (nur für den Nutzer lesbar, `chmod 600`), nie im Repo. Die geladenen Daten liegen schon in `data/`, neu laden ist nur nötig, wenn sie fehlen:

```bash
source ~/.f1env
python -m src.extraktion --jahre 2018 2019 2020 2021 --zielordner data/features_2018_2021 --protokoll data/extraction_log_2018_2021.csv < /dev/null
python -m src.extraktion --sitzung Q --jahre 2022 2023 2024 2025 --zielordner data/features_quali --protokoll data/extraction_log_quali.csv < /dev/null
python -m src.extraktion --abstaende --jahre 2022 2023 2024 2025 --zielordner data/traffic --protokoll data/traffic_log.csv < /dev/null
python -m src.extraktion --abstaende --jahre 2018 2019 2020 2021 --zielordner data/traffic --protokoll data/traffic_log_2018_2021.csv < /dev/null
```

`< /dev/null` verhindert, dass FastF1 im Terminal nach dem Konto fragt und hängen bleibt. FastF1 erlaubt nur eine begrenzte Zahl von Abrufen pro Stunde; der Lauf wartet dann von selbst.

## Server

Für die schweren Läufe (Stufe B, das 1D-CNN auf einer GPU) gibt es den KIGS-Server der OTH: Zugang, Regeln und Vorgehen in [server.md](server.md).

## Reihenfolge der Notebooks

**Einstieg ist `00_bericht`:** der Bericht zur Abgabe, ein Notebook mit Inhaltsverzeichnis, Kurzfassung, Kapiteln 1 bis 11 und Anhang. Es fasst 01 bis 08 zusammen, zeigt alle Abbildungen nummeriert und prüft die Kernaussagen an den Ergebnissen. Die Detailnotebooks 01 bis 08 bauen aufeinander auf:

| Notebook | Inhalt |
|---|---|
| `00_bericht` | Bericht zur Abgabe: alles aus 01 bis 08 in Kapiteln, Rechenzellen für jedes Werkzeug (Modus `neu`) |
| `01_daten_und_exploration` | Daten, Kanäle, erste Auffälligkeiten |
| `02_aufbereitung` | Filter, Normierung, Rennmittel, Splits, Rang der Fahrer für die Farben; schreibt `data/prepared.parquet` und `data/fahrer_rang.csv` |
| `03_stufe_a_teamkollegen` | Stufe A: zwei Teamkollegen, Tuning, 1D-CNN |
| `04_stufe_b_alle_fahrer` | Stufe B: alle Fahrer, Kontrollmodell, teamrelative Merkmale |
| `05_stufe_c_teamwechsler` | Stufe C: Fahrer nach einem Teamwechsel |
| `06_interpretation` | Woran erkannt wird: Wichtigkeit, Lasso, Streuung, LDA-Projektion, Lernkurve, was das 1D-CNN sieht |
| `07_fazit` | Übersicht, Antwort auf „Fahrer oder Auto?“, Grenzen, Bezug zur Vorlesung |
| `08_erweiterung` | Zusatztests: Verkehr, Qualifying, Saisons 2018 bis 2021, Bruch im Reglement 2022 |

02 muss vor den übrigen laufen (es schreibt die aufbereiteten Daten). 05 schreibt `results/stage_c.csv` und `results/stage_c_rest.csv`, die 07 liest. Ausführen, z. B. alle der Reihe nach:

```bash
cd notebooks
for nb in 0*.ipynb; do ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Das dauert insgesamt wenige Minuten, weil die Notebooks die Modelle nicht selbst trainieren.

## Neu rechnen

**Über den Bericht:** `00_bericht.ipynb` kennt drei Modi, gesetzt über `BERICHT_MODUS`: `lesen` (Standard, nur `results/` lesen, auf dem Laptop in wenigen Minuten), `neu` (alles neu nach `results/neu/`, auf dem Server, etwa 57 Stunden, fortsetzbar) und `probelauf` (ausgedünnt nach `results/probelauf/`, etwa ein bis zwei Stunden). Befehl und Ablauf stehen im Anhang A des Berichts und in [server.md](server.md), Abschnitt „Bericht auf dem Server rechnen“.

**Einzeln mit den Skripten:**

Die Notebooks laden die Ergebnisse der Modelle aus `results/*.csv`. Trainiert wird auf dem Server (siehe [server.md](server.md)) mit den Skripten in `scripts/`:

| Skript | schreibt | für Notebook |
|---|---|---|
| `python -m scripts.rechne_tuning` | `results/tuning_<modell>.csv` | 03, 04 |
| `python -m scripts.rechne_tuning_stufe_a same_race_halves\|loro` | `results/tuning_stage_a_*.csv` | 03 |
| `python -m scripts.rechne_stufe_a` | `results/stage_a_<modus>.csv` | 03 |
| `python -m scripts.rechne_stufe_b [abschnitt ...]` | `results/stage_b_*.csv` | 04, 05, 07 |
| `python -m scripts.rechne_stufe_c [modell ...]` | `results/stage_c_<modell>.csv` | 05 |
| `python -m scripts.rechne_tuning_cnn` (GPU) | `results/tuning_cnn.csv` | 03 bis 05 |
| `python -m scripts.rechne_stufe_a --mit-cnn` (GPU) | `results/stage_a_<modus>_cnn.csv` | 03, 07 |
| `python -m scripts.rechne_stufe_b main season teamrel --mit-cnn` (GPU) | `results/stage_b_*_cnn.csv` | 04, 05, 07 |
| `python -m scripts.rechne_stufe_c cnn` (GPU) | `results/stage_c_cnn.csv` | 05 |
| `python -m scripts.rechne_cnn_pruefungen` (GPU) | `results/cnn_pruefungen.csv`, `cnn_saliency.csv` | 06, 07 |
| `python -m scripts.rechne_interpretation [abschnitt ...]` | `results/importance_forest.csv`, `lasso_coef*.csv`, `learning_curve.csv`, `lda_projection.csv` | 06 |
| `python -m scripts.erweiterung_verkehr` | `results/explore_traffic.csv` | 08 |
| `python -m scripts.erweiterung_daten [quali cross era_b era_c]` | `results/explore_ext_<teil>.csv` | 08 |
| `python -m scripts.erweiterung_daten more_b --modelle logreg_l2 lda cnn` (CNN auf der GPU) | `results/explore_ext_more_b_*.csv` | 08 |

Fertige Ergebnisse werden nicht neu gerechnet. Um ein Ergebnis neu zu rechnen, die betreffende CSV in `results/` löschen (oder bei Tuning und Stufe A `--neu-rechnen` angeben), das Skript erneut starten, die CSV zurück auf den Mac holen und das Notebook neu ausführen. Höchstens 9 Prozesse auf dem Server (15 %, mit 2 BLAS-Threads je Prozess etwa 18 Kerne). Die CNN-Läufe nutzen eine GPU mit höchstens 3 Prozessen; `scripts/cnn_nachtlauf.sh <gpu>` rechnet sie alle nacheinander (server.md, Abschnitt „CNN (GPU)“).
