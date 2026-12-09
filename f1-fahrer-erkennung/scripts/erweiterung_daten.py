"""Erweiterung (Notebook 08): Tests mit den Daten 2018 bis 2021 und dem Qualifying.

Teile (Aufruf: python -m scripts.erweiterung_daten <teil> ... [--prozesse 9]):
  era_b   Stufe B (LORO) nur auf 2018 bis 2021
  era_c   Stufe C nur auf 2018 bis 2021 (Wechsel innerhalb der Ära)
  cross   Training Saison Y, Test Saison Y+1 für 2018 bis 2025 (Bruch im Reglement 2021 -> 2022)
  quali   Training auf Rennrunden 2022 bis 2025, Test auf Qualifying-Runden derselben Wochenenden
  more_b  Stufe B 2022 bis 2025 (LORO und Saisontest 2025, dieselben Testrunden wie Notebook 04), das Training
          jeder Aufteilung zusätzlich mit allen Runden 2018 bis 2021 derselben Fahrer; Modelle über --modelle
          (Standard logreg_l2 lda logreg_l1 forest; cnn auf der GPU, höchstens 3 Prozesse)
Ergebnisse: results/explore_ext_<teil>.csv, für more_b je Split und Modell results/explore_ext_more_b_<split>_<modell>.csv
und die Vorhersagen je Testrunde results/explore_ext_more_b_pred_<split>_<modell>.csv. Fertige Dateien werden
übersprungen (zum Neurechnen löschen).
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.bewertung import ueber_aufteilungen_bewerten
from src.cnn import HOECHSTENS_GPU_PROZESSE, cnn_mit_besten_einstellungen
from src.einstellungen_waehlen import tuning_rennen_waehlen
from src.konstanten import DATENORDNER, ERGEBNISORDNER, rundenschwelle
from src.modelle import modelle_erzeugen
from src.stufe_b import ergebnistabelle, stufe_b_rechnen
from src.stufe_c import hat_team_gewechselt, stufe_c_rechnen, teamwechsel_finden

HOECHSTENS_PROZESSE = 9   # mit 2 BLAS-Threads je Prozess etwa 18 Kerne, höchstens 15 % des Servers (Vorgabe Janik)
ORDNER_2018_BIS_2021 = DATENORDNER / "features_2018_2021"
ORDNER_QUALIFYING = DATENORDNER / "features_quali"
LINEARE_MODELLE = ("logreg_l2", "lda")


def aera_stufe_b(prozesse):
    """Stufe B (LORO) nur auf den Saisons 2018 bis 2021."""
    runden = aufbereiten(merkmale_laden(ORDNER_2018_BIS_2021))
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    print(f"{len(runden)} Runden, {len(geeignete_fahrer(runden))} Fahrer", flush=True)
    modelle = modelle_erzeugen()
    ergebnisse = stufe_b_rechnen(runden, {name: modelle[name] for name in LINEARE_MODELLE}, "loro",
                                 nie_testen=tuning_rennen, prozesse=prozesse)
    return ergebnistabelle(ergebnisse)


def aera_stufe_c(prozesse):
    """Stufe C nur auf den Saisons 2018 bis 2021 (Wechsel innerhalb dieser Jahre)."""
    runden = aufbereiten(merkmale_laden(ORDNER_2018_BIS_2021))
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    print(teamwechsel_finden(runden).to_string(), flush=True)
    ergebnisse = [stufe_c_rechnen(runden, name, nie_testen=tuning_rennen, prozesse=prozesse, rennen_gruppen=5)
                  .assign(model=name) for name in LINEARE_MODELLE + ("logreg_l1",)]
    return pd.concat(ergebnisse, ignore_index=True)


def fahrer_mit_genug_runden(fahrer: np.ndarray, mindestrunden: int = 100) -> pd.Index:
    """Fahrer mit mindestens `mindestrunden` Runden (im Probelauf ein Fünftel davon)."""
    rundenzahl = pd.Series(fahrer).value_counts()
    return rundenzahl[rundenzahl >= rundenschwelle(mindestrunden)].index


def saison_zu_saison(prozesse):
    """Training auf einer Saison, Test auf der nächsten, getrennt nach Fahrern mit und ohne Teamwechsel."""
    runden = pd.concat([aufbereiten(merkmale_laden(ORDNER_2018_BIS_2021)), aufbereiten(merkmale_laden())],
                       ignore_index=True)
    merkmale, fahrer, jahre = merkmalsmatrix(runden), runden["driver"].to_numpy(), runden["year"].to_numpy()
    modelle = modelle_erzeugen()
    zeilen = []
    for jahr in range(2018, 2025):
        im_trainingsjahr = jahre == jahr
        genug_runden = fahrer_mit_genug_runden(fahrer[im_trainingsjahr])
        training = np.flatnonzero(im_trainingsjahr & np.isin(fahrer, genug_runden))
        test = np.flatnonzero((jahre == jahr + 1) & np.isin(fahrer, genug_runden))
        gewechselt = hat_team_gewechselt(runden.iloc[test], runden.iloc[training], jahr + 1)
        for name in LINEARE_MODELLE:
            bewertung = ueber_aufteilungen_bewerten(modelle[name], merkmale, fahrer, [(training, test)], prozesse=1)
            richtig = bewertung.wahre_fahrer == bewertung.vorhergesagte_fahrer
            wechsel_je_testrunde = gewechselt[np.searchsorted(test, bewertung.testzeilen)]
            zeilen.append(dict(
                train=jahr, test=jahr + 1, model=name, n_drivers=len(genug_runden), accuracy=bewertung.genauigkeit,
                same_team=richtig[~wechsel_je_testrunde].mean(),
                moved_team=richtig[wechsel_je_testrunde].mean() if wechsel_je_testrunde.any() else np.nan,
                n_moved_laps=int(wechsel_je_testrunde.sum()),
                n_moved_drivers=int(len(set(bewertung.wahre_fahrer[wechsel_je_testrunde]))),
                chance=1 / len(genug_runden)))
            print(zeilen[-1], flush=True)
    return pd.DataFrame(zeilen)


def qualifying(prozesse):
    """Training auf Rennrunden, Test auf Qualifying-Runden derselben Wochenenden (zum Vergleich auch Rennrunden)."""
    rennrunden = aufbereiten(merkmale_laden())
    rennrunden = rennrunden[rennrunden["driver"].isin(geeignete_fahrer(rennrunden))].reset_index(drop=True)
    qualifying_runden = aufbereiten(merkmale_laden(ORDNER_QUALIFYING), kraftstoff_trend=False)   # kein Kraftstoff-Trend
    qualifying_runden = qualifying_runden[qualifying_runden["driver"].isin(set(rennrunden["driver"]))].reset_index(drop=True)
    runden = pd.concat([rennrunden.assign(session="R"), qualifying_runden.assign(session="Q")], ignore_index=True)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    rennen, ist_qualifying = runden["race_id"].to_numpy(), (runden["session"] == "Q").to_numpy()
    alle_rennen = np.unique(rennen[~ist_qualifying])
    aufteilungen_rennen, aufteilungen_qualifying = [], []
    for _, testgruppe in GroupKFold(n_splits=10).split(alle_rennen, groups=alle_rennen):
        zurueckgehalten = np.isin(rennen, alle_rennen[testgruppe])
        training = np.flatnonzero(~ist_qualifying & ~zurueckgehalten)
        aufteilungen_rennen.append((training, np.flatnonzero(~ist_qualifying & zurueckgehalten)))
        aufteilungen_qualifying.append((training, np.flatnonzero(ist_qualifying & zurueckgehalten)))
    print(f"{(~ist_qualifying).sum()} Rennrunden, {ist_qualifying.sum()} Qualifying-Runden, "
          f"{len(set(fahrer))} Fahrer", flush=True)
    modelle = modelle_erzeugen()
    teams = runden["team"].to_numpy()
    haeufigstes_team = runden.groupby("driver")["team"].agg(lambda team: team.mode().iloc[0]).to_dict()
    zeilen = []
    for name in LINEARE_MODELLE:
        for testart, aufteilungen in (("Rennen", aufteilungen_rennen), ("Qualifying", aufteilungen_qualifying)):
            bewertung = ueber_aufteilungen_bewerten(modelle[name], merkmale, fahrer, aufteilungen, prozesse=prozesse)
            team_genauigkeit = np.mean(teams[bewertung.testzeilen] == np.array(
                [haeufigstes_team[vorhersage] for vorhersage in bewertung.vorhergesagte_fahrer]))
            zeilen.append(dict(model=name, test=testart, n_laps=len(bewertung.wahre_fahrer),
                               accuracy=bewertung.genauigkeit, top3=bewertung.top3,
                               team_accuracy_approx=team_genauigkeit))
            print(zeilen[-1], flush=True)
    return pd.DataFrame(zeilen)


MODELLE_MEHR_TRAINING = ("logreg_l2", "lda", "logreg_l1", "forest")


def mehr_training(prozesse, modellnamen=MODELLE_MEHR_TRAINING):
    """Stufe B 2022 bis 2025 mit den Runden 2018 bis 2021 derselben Fahrer als zusätzlichem Training."""
    runden = aufbereiten(merkmale_laden())
    aeltere_runden = aufbereiten(merkmale_laden(ORDNER_2018_BIS_2021))     # Rennmittel je Rennen, je Ära für sich
    tuning_rennen = tuning_rennen_waehlen(runden[runden["driver"].isin(geeignete_fahrer(runden))])
    fahrer = set(geeignete_fahrer(runden))
    print(f"{len(runden)} Runden 2022 bis 2025, dazu {aeltere_runden['driver'].isin(fahrer).sum()} Runden 2018 bis 2021 "
          f"von {aeltere_runden.loc[aeltere_runden['driver'].isin(fahrer), 'driver'].nunique()} der {len(fahrer)} Fahrer",
          flush=True)
    klassische_modelle = modelle_erzeugen()
    for name in modellnamen:
        ist_cnn = name == "cnn"
        modell = cnn_mit_besten_einstellungen() if ist_cnn else klassische_modelle[name]
        ordner = ERGEBNISORDNER
        ordner.mkdir(parents=True, exist_ok=True)
        for split in ("loro", "season"):
            pfad = ordner / f"explore_ext_more_b_{split}_{name}.csv"
            if pfad.exists():
                print(f"  {split}/{name}: vorhanden", flush=True)
                continue
            startzeit = time.perf_counter()
            ergebnis = stufe_b_rechnen(runden, {name: modell}, split, nie_testen=tuning_rennen,
                                       prozesse=min(prozesse, HOECHSTENS_GPU_PROZESSE) if ist_cnn else prozesse,
                                       zusatz_training=aeltere_runden)[name]
            ergebnis.vorhersagen.to_csv(ordner / f"explore_ext_more_b_pred_{split}_{name}.csv", index=False)
            tabelle = ergebnistabelle({name: ergebnis}).assign(tag=f"more_b_{split}", seconds=time.perf_counter() - startzeit)
            tabelle.to_csv(pfad, index=False)
            print(f"  {split}/{name}: Fahrer {ergebnis.genauigkeit:.3f}, Team {ergebnis.team_genauigkeit:.3f}, "
                  f"im Team {ergebnis.genauigkeit_im_team:.3f}, {tabelle['seconds'].iloc[0]:.0f} s", flush=True)


# Die Namen der Teile stehen in den Dateinamen der Ergebnisse und bleiben deshalb englisch.
TEILE = {"era_b": aera_stufe_b, "era_c": aera_stufe_c, "cross": saison_zu_saison, "quali": qualifying,
         "more_b": mehr_training}


def erweiterung_teil(teil, prozesse=9, modellnamen=MODELLE_MEHR_TRAINING) -> None:
    """Einen Teil rechnen und speichern; liegt seine Datei schon vor, nichts tun (more_b prüft je Split und Modell)."""
    if teil not in TEILE:
        raise ValueError(f"unbekannter Teil {teil}")
    prozesse = max(1, min(prozesse, HOECHSTENS_PROZESSE))
    warnings.filterwarnings("ignore")
    print(f"\n== {teil} ==", flush=True)
    if teil == "more_b":                               # schreibt je Split und Modell eigene Dateien
        mehr_training(prozesse, modellnamen)
        return
    pfad = ERGEBNISORDNER / f"explore_ext_{teil}.csv"
    if pfad.exists():
        print(f"  {pfad.name}: vorhanden", flush=True)
        return
    TEILE[teil](prozesse).to_csv(pfad, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("teile", nargs="*", default=["era_b", "era_c", "cross", "quali"])   # more_b nur ausdrücklich
    parser.add_argument("--prozesse", type=int, default=9)
    parser.add_argument("--modelle", nargs="+", default=list(MODELLE_MEHR_TRAINING), help="nur für more_b")
    argumente = parser.parse_args()
    for teil in argumente.teile:
        erweiterung_teil(teil, prozesse=argumente.prozesse, modellnamen=argumente.modelle)


if __name__ == "__main__":
    main()
