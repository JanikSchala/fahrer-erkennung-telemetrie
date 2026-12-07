"""Ergebnisse zwischenspeichern: teure Tabellen einmal rechnen, danach aus der CSV laden."""
from pathlib import Path
from typing import Callable

import pandas as pd

from src.konstanten import AUFBEREITETE_DATEN, ERGEBNISORDNER


def zwischengespeichert(pfad: Path, berechnen: Callable[[], pd.DataFrame], neu_rechnen: bool = False) -> pd.DataFrame:
    """Die CSV unter pfad laden, wenn es sie gibt; sonst berechnen() ausführen und das Ergebnis dort speichern."""
    pfad = Path(pfad)
    if pfad.exists() and not neu_rechnen:
        return pd.read_csv(pfad)
    tabelle = berechnen()
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tabelle.to_csv(pfad, index=False)
    return tabelle


# Woher eine Ergebnisdatei kommt: Anfang des Dateinamens → Skript oder Notebook, das sie schreibt.
# Die erste passende Zeile gilt, deshalb stehen längere Anfänge vor kürzeren (tuning_stage_a_ und tuning_cnn vor tuning_).
HERKUNFT = {"prepared.parquet": "Notebook 02, schreibt data/prepared.parquet", "tuning_stage_a_": "scripts.rechne_tuning_stufe_a",
            "tuning_cnn": "scripts.rechne_tuning_cnn", "cnn_": "scripts.rechne_cnn_pruefungen",
            "tuning_": "scripts.rechne_tuning",
            "stage_a_": "scripts.rechne_stufe_a", "stage_b_": "scripts.rechne_stufe_b", "confusion_": "Notebook 04",
            "stage_c_rest": "Notebook 05", "stage_c.csv": "Notebook 05", "stage_c_": "scripts.rechne_stufe_c",
            "importance_": "scripts.rechne_interpretation", "lasso_": "scripts.rechne_interpretation",
            "learning_curve": "scripts.rechne_interpretation", "lda_projection": "scripts.rechne_interpretation",
            "explore_traffic": "scripts.erweiterung_verkehr", "explore_ext_": "scripts.erweiterung_daten"}


def vorhanden_oder_fehler(*dateien: str, ergebnisordner: Path = ERGEBNISORDNER) -> None:
    """Prüft, ob die Ergebnisdateien da sind; sonst ein Fehler, der sagt, womit sie entstehen."""
    def pfad(datei):
        return AUFBEREITETE_DATEN if datei == "prepared.parquet" else Path(ergebnisordner) / datei

    def herkunft(datei):
        return next((quelle for anfang, quelle in HERKUNFT.items() if datei.startswith(anfang)),
                    "README, Abschnitt Neu rechnen")

    fehlend = [datei for datei in dateien if not pfad(datei).exists()]
    if fehlend:
        raise FileNotFoundError("Es fehlen: " + "; ".join(f"{datei} (aus {herkunft(datei)})" for datei in fehlend)
                                + ". Siehe README, Abschnitt „Neu rechnen“.")
