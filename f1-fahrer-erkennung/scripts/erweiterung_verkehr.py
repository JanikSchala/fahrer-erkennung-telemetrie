"""Erweiterung (Notebook 08): Hilft es, Runden im Verkehr aus dem Training zu nehmen?

Stufe B, LORO, L2 und LDA. Training: alle Runden bzw. nur Runden mit mindestens 1 s / 2 s Abstand zum
Vordermann am Rundenstart. Test: immer alle Runden des Testrennens, ausgewertet nach Abstand.
Aufruf auf dem Server: python -m scripts.erweiterung_verkehr --prozesse 9
Ergebnis: results/explore_traffic.csv (liegt sie schon vor, wird nichts gerechnet; zum Neurechnen löschen).
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.bewertung import ueber_aufteilungen_bewerten
from src.einstellungen_waehlen import tuning_rennen_waehlen
from src.konstanten import DATENORDNER, ERGEBNISORDNER, ZUFALLSSTARTWERT
from src.modelle import modelle_erzeugen
from src.stufe_b import aufteilungen_stufe_b

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
# Trainingsvarianten: Name (Spalte in der CSV) → Mindestabstand zum Vordermann in Sekunden
MINDESTABSTAND = {"alle": None, "ab 1 s": 1.0, "ab 2 s": 2.0}
ABSTANDSKLASSEN = [0, 1, 2, np.inf]
KLASSENNAMEN = ["unter 1 s", "1 bis 2 s", "ab 2 s"]


def abstaende_laden() -> pd.DataFrame:
    """Abstand zum Vordermann je Runde aus data/traffic (geschrieben von src.extraktion --abstaende)."""
    dateien = sorted((DATENORDNER / "traffic").glob("202[2-5]_*.parquet"))
    return pd.concat((pd.read_parquet(datei) for datei in dateien), ignore_index=True)


def verkehr_rechnen(runden, tuning_rennen, prozesse) -> pd.DataFrame:
    """Je Trainingsvariante und Modell die Genauigkeit über alle Testrunden und je Abstandsklasse."""
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    abstand = runden["gap_ahead_s"].to_numpy()
    aufteilungen = list(aufteilungen_stufe_b(runden, "loro", tuning_rennen))
    print(f"{len(runden)} Runden, {len(aufteilungen)} Testrennen, prozesse={prozesse}", flush=True)

    modelle = modelle_erzeugen()
    zeilen = []
    varianten = {}
    zufall = np.random.default_rng(ZUFALLSSTARTWERT)
    for variante, mindestabstand in MINDESTABSTAND.items():
        behalten = np.ones(len(runden), bool) if mindestabstand is None else ~(abstand < mindestabstand)   # ohne Abstand bleibt drin
        varianten[variante] = behalten
        if mindestabstand is not None:   # Kontrolle: gleich viele Runden zufällig weglassen statt der Verkehrsrunden
            varianten[f"zufällig wie {variante}"] = zufall.random(len(runden)) < behalten.mean()
    for variante, behalten in varianten.items():
        gefilterte_aufteilungen = [(training[behalten[training]], test) for training, test in aufteilungen]
        for name in ("logreg_l2", "lda"):
            bewertung = ueber_aufteilungen_bewerten(modelle[name], merkmale, fahrer, gefilterte_aufteilungen,
                                                    prozesse=prozesse)
            richtig = pd.Series(bewertung.wahre_fahrer == bewertung.vorhergesagte_fahrer)
            abstandsklasse = pd.cut(pd.Series(abstand[bewertung.testzeilen]), ABSTANDSKLASSEN, right=False,
                                    labels=KLASSENNAMEN)
            zeile = {"training": variante, "model": name, "train_share": float(behalten.mean()),
                     "alle Testrunden": bewertung.genauigkeit}
            zeile.update(richtig.groupby(abstandsklasse, observed=False).mean().to_dict())
            zeilen.append(zeile)
            print(zeile, flush=True)
    return pd.DataFrame(zeilen)


def verkehr_laufen(prozesse=9) -> None:
    """Verkehrsfilter rechnen und nach explore_traffic.csv schreiben; liegt die Datei schon vor, nichts tun."""
    pfad = ERGEBNISORDNER / "explore_traffic.csv"
    if pfad.exists():
        print("explore_traffic.csv: vorhanden", flush=True)
        return
    prozesse = max(1, min(prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    alle_runden = alle_runden.merge(abstaende_laden(), on=["race_id", "driver", "lap_number"], how="left")
    tuning_rennen = tuning_rennen_waehlen(alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))])
    runden = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    verkehr_rechnen(runden, tuning_rennen, prozesse).to_csv(pfad, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=9)
    argumente = parser.parse_args()
    verkehr_laufen(prozesse=argumente.prozesse)


if __name__ == "__main__":
    main()
