"""Stufe B auf dem Server rechnen. Aufruf: python -m scripts.rechne_stufe_b [abschnitt ...] [--prozesse 8]

Abschnitte: main (LORO, alle Modelle), balanced (L2, LDA, Random Forest mit gleich gewichteten Fahrern),
nuisance (Kontrollmodell LORO), season (Saisontest mit Kontrollmodell), shuffle (zufällige Teilung als Beispiel
für ein Datenleck), channels, grid, align, fuel (Varianten, L2 bzw. LDA, group10),
teamrel (teamrelative Merkmale, LORO und Saison, Einstellungen aus tuning_teamrel_*).
Je Abschnitt und Modell results/stage_b_<kennung>_<modell>.csv (eine Zeile) und für die Hauptläufe
results/stage_b_pred_<kennung>_<modell>.csv (Vorhersage je Testrunde). Fertiges wird nicht neu gerechnet.
Tuning-Rennen sind nie Testrennen.
Mit --mit-cnn rechnen main, season und teamrel nur das 1D-CNN (Dateien stage_b_<kennung>_cnn.csv, Einstellungen
aus results/tuning_cnn.csv, höchstens 3 Prozesse auf einer GPU); die übrigen Modelle bleiben unberührt.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.aufbereitung import (aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix, raster_vergroebern,
                              teammittel_abziehen)
from src.bewertung import ueber_aufteilungen_bewerten
from src.cnn import HOECHSTENS_GPU_PROZESSE, cnn_ergebnisordner, cnn_mit_besten_einstellungen, fuer_rauchtest_ausduennen
from src.einstellungen_waehlen import GITTER_KONTROLLMODELL, modelle_mit_besten_einstellungen, tuning_rennen_waehlen
from src.konstanten import ERGEBNISORDNER
from src.modelle import mit_gleich_gewichteten_fahrern, modelle_erzeugen
from src.stufe_b import ergebnistabelle, stufe_b_rechnen

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
# Die Namen der Abschnitte stehen in den Dateinamen der Ergebnisse und bleiben deshalb englisch.
ABSCHNITTE = ["main", "balanced", "nuisance", "season", "shuffle", "channels", "grid", "align", "fuel", "teamrel"]
KANALAUSWAHL = {"speed": ("speed",), "speed_throttle": ("speed", "throttle"),
                "speed_throttle_brake": ("speed", "throttle", "brake"),
                "all_channels": ("speed", "throttle", "brake", "gear"), "all": None}


def stufe_b_speichern(kennung, runden, modelle, aufteilung, nie_testen, prozesse, vorhersagen_speichern=False,
                      ordner=None, **weitere_einstellungen):
    """Je Modell Stufe B rechnen und als CSV speichern (in ordner, sonst results/), außer die Datei liegt schon vor."""
    ordner = ordner or ERGEBNISORDNER
    for name, modell in modelle.items():
        pfad = ordner / f"stage_b_{kennung}_{name}.csv"
        if pfad.exists():
            print(f"  {kennung}/{name}: vorhanden", flush=True)
            continue
        startzeit = time.perf_counter()
        ergebnisse = stufe_b_rechnen(runden, {name: modell}, aufteilung, nie_testen=nie_testen, prozesse=prozesse,
                                     **weitere_einstellungen)
        tabelle = ergebnistabelle(ergebnisse).assign(tag=kennung, seconds=time.perf_counter() - startzeit)
        if vorhersagen_speichern:
            ergebnisse[name].vorhersagen.to_csv(ordner / f"stage_b_pred_{kennung}_{name}.csv", index=False)
        tabelle.to_csv(pfad, index=False)
        zeile = tabelle.iloc[0]
        print(f"  {kennung}/{name}: Fahrer {zeile.accuracy:.3f}, Team {zeile.team_accuracy:.3f}, "
              f"Top-3 {zeile.top3:.3f}, Zufall {zeile.chance:.3f}, {zeile.seconds:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("abschnitte", nargs="*", default=ABSCHNITTE)
    parser.add_argument("--prozesse", type=int, default=8)
    parser.add_argument("--mit-cnn", action="store_true", help="main, season, teamrel nur mit dem 1D-CNN")
    argumente = parser.parse_args()
    prozesse = max(1, min(argumente.prozesse, HOECHSTENS_GPU_PROZESSE if argumente.mit_cnn else HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")

    rohdaten = merkmale_laden()
    runden = aufbereiten(rohdaten)
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    if argumente.mit_cnn:
        if set(argumente.abschnitte) - {"main", "season", "teamrel"}:
            raise SystemExit("--mit-cnn gibt es nur für main, season und teamrel")
        runden = fuer_rauchtest_ausduennen(runden)
        nur_cnn = {"cnn": cnn_mit_besten_einstellungen()}
        cnn_ordner = cnn_ergebnisordner()
    print(f"{len(runden)} Runden, {len(tuning_rennen)} Tuning-Rennen nie im Test, prozesse={prozesse}", flush=True)
    modelle = modelle_erzeugen()
    kontrollmodelle = {name: modell for name, modell in modelle_mit_besten_einstellungen("tuning_nuisance_").items()
                       if name in GITTER_KONTROLLMODELL}
    nur_l2 = {"logreg_l2": modelle["logreg_l2"]}

    for abschnitt in argumente.abschnitte:
        print(f"\n== {abschnitt} ==", flush=True)
        if argumente.mit_cnn:
            if abschnitt == "main":
                stufe_b_speichern("loro", runden, nur_cnn, "loro", tuning_rennen, prozesse, vorhersagen_speichern=True,
                                  ordner=cnn_ordner)
            elif abschnitt == "season":
                stufe_b_speichern("season", runden, nur_cnn, "season", tuning_rennen, prozesse, vorhersagen_speichern=True,
                                  ordner=cnn_ordner)
            else:                                      # teamrel: CNN-Einstellungen aus dem Tuning ohne Teamabzug
                teamrelativ = teammittel_abziehen(runden).reset_index(drop=True)
                stufe_b_speichern("loro_teamrel", teamrelativ, nur_cnn, "loro", tuning_rennen, prozesse,
                                  vorhersagen_speichern=True, ordner=cnn_ordner)
                stufe_b_speichern("season_teamrel", teamrelativ, nur_cnn, "season", tuning_rennen, prozesse,
                                  vorhersagen_speichern=True, ordner=cnn_ordner)
        elif abschnitt == "main":
            reihenfolge = ["lda", "logreg_l2", "knn", "tree", "forest", "logreg_l1"]
            stufe_b_speichern("loro", runden, {name: modelle[name] for name in reihenfolge}, "loro", tuning_rennen,
                              prozesse, vorhersagen_speichern=True)
        elif abschnitt == "balanced":
            stufe_b_speichern("loro_balanced", runden,
                              {name: mit_gleich_gewichteten_fahrern(modelle[name]) for name in ("lda", "logreg_l2", "forest")},
                              "loro", tuning_rennen, prozesse, vorhersagen_speichern=True)
        elif abschnitt == "nuisance":
            stufe_b_speichern("loro_nuisance", runden, kontrollmodelle, "loro", tuning_rennen, prozesse,
                              vorhersagen_speichern=True, merkmalsart="nuisance")
        elif abschnitt == "season":
            stufe_b_speichern("season", runden, modelle, "season", tuning_rennen, prozesse, vorhersagen_speichern=True)
            stufe_b_speichern("season_nuisance", runden, kontrollmodelle, "season", tuning_rennen, prozesse,
                              vorhersagen_speichern=True, merkmalsart="nuisance")
        elif abschnitt == "shuffle":
            pfad = ERGEBNISORDNER / "stage_b_shuffle_logreg_l2.csv"
            if not pfad.exists():
                geeignet = runden[runden["driver"].isin(geeignete_fahrer(runden))].reset_index(drop=True)
                training, test = train_test_split(np.arange(len(geeignet)), test_size=0.2, shuffle=True, random_state=42)
                bewertung = ueber_aufteilungen_bewerten(modelle["logreg_l2"], merkmalsmatrix(geeignet),
                                                        geeignet["driver"].to_numpy(), [(training, test)])
                pd.DataFrame([{"model": "logreg_l2", "split": "shuffle", "accuracy": bewertung.genauigkeit,
                               "top3": bewertung.top3, "tag": "shuffle"}]).to_csv(pfad, index=False)
                print(f"  shuffle/logreg_l2: {bewertung.genauigkeit:.3f}", flush=True)
        elif abschnitt == "channels":
            for bezeichnung, kanaele in KANALAUSWAHL.items():
                stufe_b_speichern(f"channels_{bezeichnung}", runden, nur_l2, "group10", tuning_rennen, prozesse,
                                  kanaele=kanaele)
        elif abschnitt == "grid":
            for rasterpunkte in (100, 200):
                stufe_b_speichern(f"grid_{rasterpunkte}", raster_vergroebern(runden, rasterpunkte), nur_l2, "group10",
                                  tuning_rennen, prozesse)
        elif abschnitt == "align":
            stufe_b_speichern("align", aufbereiten(rohdaten, ausrichten=True), nur_l2, "group10", tuning_rennen, prozesse)
        elif abschnitt == "fuel":
            nur_lda = {"lda": modelle["lda"]}
            stufe_b_speichern("fuel_trend_lda", runden, nur_lda, "group10", tuning_rennen, prozesse)
            ohne_trend = aufbereiten(rohdaten, kraftstoff_trend=False)
            stufe_b_speichern("fuel_none", ohne_trend, {**nur_l2, **nur_lda}, "group10", tuning_rennen, prozesse)
        elif abschnitt == "teamrel":
            modellnamen = ("lda", "logreg_l2", "forest")
            fehlend = [name for name in modellnamen if not (ERGEBNISORDNER / f"tuning_teamrel_{name}.csv").exists()]
            if fehlend:
                raise SystemExit(f"Tuning fehlt: {fehlend} (rechne_tuning --teamrelativ)")
            teamrelative_modelle = {name: modell for name, modell
                                    in modelle_mit_besten_einstellungen("tuning_teamrel_").items() if name in modellnamen}
            teamrelativ = teammittel_abziehen(runden).reset_index(drop=True)
            stufe_b_speichern("loro_teamrel", teamrelativ, teamrelative_modelle, "loro", tuning_rennen, prozesse,
                              vorhersagen_speichern=True)
            stufe_b_speichern("season_teamrel", teamrelativ, teamrelative_modelle, "season", tuning_rennen, prozesse,
                              vorhersagen_speichern=True)
        else:
            raise SystemExit(f"unbekannter Abschnitt {abschnitt}")


if __name__ == "__main__":
    main()
