"""Prüfungen zum 1D-CNN auf dem Server (GPU). Aufruf: python -m scripts.rechne_cnn_pruefungen [--prozesse 3]

Was nutzt das Netz? Schreibt
- results/cnn_pruefungen.csv (Spalten check, variant, accuracy, accuracy_in_team, n_test):
  check "loro": je Nicht-Tuning-Rennen ein Test, Training auf allen anderen Rennen (wie Stufe B LORO).
  Varianten: basis; geglaettet (Testeingabe gleitend gemittelt, 5 Rasterpunkte); ohne_<kanal> (Kanal im Test
  auf das Trainingsmittel gesetzt); gegen_team_0.3 und gegen_team_1.0 (beim Training bestraft, wenn sich das
  Team ablesen lässt). check "season_switch": Training alle Jahre vor 2023 bzw. 2025, Test das Jahr; Varianten
  basis/gegen_team_0.3/gegen_team_1.0, je getrennt nach Fahrern im selben Team (_same_team) und im neuen Team
  (_new_team).
- results/cnn_saliency.csv: Mittel von |Gradient × Eingabe| je Rasterpunkt und Kanal auf den Tuning-Rennen,
  Modell trainiert auf allen übrigen Rennen.
Einstellungen aus results/tuning_cnn.csv. Tuning-Rennen sind nie Testrennen (außer für die Saliency, die
nichts bewertet). Bis zu 3 Prozesse auf derselben GPU.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.aufbereitung import aufbereiten, geeignete_fahrer, merkmale_laden, merkmalsmatrix
from src.cnn import (HOECHSTENS_GPU_PROZESSE, cnn_mit_besten_einstellungen, glaetten,
                     kanal_abdecken, saliency)
from src.einstellungen_waehlen import aufteilungen_bewertung, tuning_rennen_waehlen
from src.ergebnisse import zwischengespeichert
from src.konstanten import ERGEBNISORDNER, KANAELE
from src.stufe_c import hat_team_gewechselt

GEGEN_TEAM = (0.3, 1.0)
SAISONTEST_JAHRE = (2023, 2025)


def _trainieren(merkmale, fahrer, teams, training, gegen_team):
    modell = cnn_mit_besten_einstellungen(gegen_team=gegen_team)
    return modell.fit(merkmale[training], fahrer[training], teams=teams[training] if gegen_team else None)


def _vorhersagen(modell, eingabe, kollegen_je_runde) -> tuple[np.ndarray, np.ndarray]:
    """Vorhergesagter Fahrer und der wahrscheinlichste unter den Teamkollegen der Runde (None, wenn keiner bekannt)."""
    wahrscheinlichkeiten = modell.predict_proba(eingabe)
    spalte_von = {klasse: i for i, klasse in enumerate(modell.classes_)}
    im_team = [max((k for k in kollegen if k in spalte_von), key=lambda k: zeile[spalte_von[k]], default=None)
               for zeile, kollegen in zip(wahrscheinlichkeiten, kollegen_je_runde)]
    return modell.classes_[np.argmax(wahrscheinlichkeiten, axis=1)], np.array(im_team, dtype=object)


def _loro_teil(merkmale, fahrer, teams, kollegen_je_runde, training, test, gegen_team) -> tuple[np.ndarray, dict]:
    modell = _trainieren(merkmale, fahrer, teams, training, gegen_team)
    kollegen = [kollegen_je_runde[i] for i in test]
    if gegen_team:
        return test, {f"gegen_team_{gegen_team}": _vorhersagen(modell, merkmale[test], kollegen)}
    eingaben = {"basis": merkmale[test], "geglaettet": glaetten(merkmale[test])}
    eingaben.update({f"ohne_{kanal}": kanal_abdecken(merkmale[test], kanal, modell) for kanal in KANAELE})
    return test, {variante: _vorhersagen(modell, eingabe, kollegen) for variante, eingabe in eingaben.items()}


def _saisontest_teil(merkmale, fahrer, teams, kollegen_je_runde, training, test, gegen_team) -> tuple[np.ndarray, dict]:
    modell = _trainieren(merkmale, fahrer, teams, training, gegen_team)
    name = f"gegen_team_{gegen_team}" if gegen_team else "basis"
    return test, {name: _vorhersagen(modell, merkmale[test], [kollegen_je_runde[i] for i in test])}


def _saliency_teil(merkmale, fahrer, teams, training, test) -> pd.DataFrame:
    modell = _trainieren(merkmale, fahrer, teams, training, 0.0)
    return saliency(modell, merkmale[test], fahrer[test]).rename_axis("point").reset_index()


def _zeile(check, variante, wahr, vorhergesagt, im_team, zwei_im_team) -> dict:
    return {"check": check, "variant": variante, "accuracy": float(np.mean(vorhergesagt == wahr)),
            "accuracy_in_team": float(np.mean(im_team[zwei_im_team] == wahr[zwei_im_team])), "n_test": len(wahr)}


def pruefungen_rechnen(runden: pd.DataFrame, tuning_rennen: list[str], prozesse: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    merkmale = merkmalsmatrix(runden).astype(np.float32)
    fahrer, teams, jahre = (runden[spalte].to_numpy() for spalte in ("driver", "team", "year"))
    kollegen = runden.groupby(["race_id", "team"])["driver"].agg(lambda namen: sorted(set(namen))).to_dict()
    kollegen_je_runde = [kollegen[(rennen, team)] for rennen, team in zip(runden["race_id"], runden["team"])]
    zwei_im_team = np.array([len(k) >= 2 for k in kollegen_je_runde])
    nicht_tuning = ~runden["race_id"].isin(tuning_rennen).to_numpy()

    auftraege = [delayed(_saliency_teil)(merkmale, fahrer, teams, np.flatnonzero(nicht_tuning),
                                         np.flatnonzero(~nicht_tuning))]
    saisontests = []
    for jahr in SAISONTEST_JAHRE:
        training = np.flatnonzero(jahre < jahr)
        test = np.flatnonzero((jahre == jahr) & nicht_tuning & np.isin(fahrer, fahrer[training]))
        saisontests.append((jahr, test, hat_team_gewechselt(runden.iloc[test], runden.iloc[training], jahr)))
        auftraege += [delayed(_saisontest_teil)(merkmale, fahrer, teams, kollegen_je_runde, training, test, staerke)
                      for staerke in (0.0, *GEGEN_TEAM)]
    auftraege += [delayed(_loro_teil)(merkmale, fahrer, teams, kollegen_je_runde, training, test, staerke)
                  for staerke in (0.0, *GEGEN_TEAM) for training, test in aufteilungen_bewertung(runden, tuning_rennen)]
    print(f"{len(auftraege)} Netze zu trainieren", flush=True)
    karte, *teile = Parallel(n_jobs=prozesse, verbose=5)(auftraege)

    saison_teile, loro_teile = teile[:3 * len(SAISONTEST_JAHRE)], teile[3 * len(SAISONTEST_JAHRE):]
    zeilen = []
    gesammelt: dict = {}
    for test, varianten in loro_teile:
        for variante, (vorhergesagt, im_team) in varianten.items():
            gesammelt.setdefault(variante, []).append((test, vorhergesagt, im_team))
    for variante, stuecke in gesammelt.items():
        test = np.concatenate([stueck[0] for stueck in stuecke])
        zeilen.append(_zeile("loro", variante, fahrer[test], np.concatenate([s[1] for s in stuecke]),
                             np.concatenate([s[2] for s in stuecke]), zwei_im_team[test]))
    gewechselt_je_zeile = {}
    for _, test, gewechselt in saisontests:
        gewechselt_je_zeile.update(dict(zip(test, gewechselt)))
    gesammelt = {}
    for test, varianten in saison_teile:
        for variante, (vorhergesagt, im_team) in varianten.items():
            gesammelt.setdefault(variante, []).append((test, vorhergesagt, im_team))
    for variante, stuecke in gesammelt.items():
        test = np.concatenate([stueck[0] for stueck in stuecke])
        vorhergesagt = np.concatenate([s[1] for s in stuecke])
        im_team = np.concatenate([s[2] for s in stuecke])
        neu = np.array([gewechselt_je_zeile[i] for i in test])
        for gruppe, auswahl in (("same_team", ~neu), ("new_team", neu)):
            zeilen.append(_zeile("season_switch", f"{variante}_{gruppe}", fahrer[test][auswahl], vorhergesagt[auswahl],
                                 im_team[auswahl], zwei_im_team[test][auswahl]))
    return pd.DataFrame(zeilen), karte


def cnn_pruefungen_laufen(prozesse=HOECHSTENS_GPU_PROZESSE) -> None:
    """Prüfungen und Saliency rechnen und nach cnn_pruefungen.csv und cnn_saliency.csv schreiben (Fertiges bleibt)."""
    prozesse = max(1, min(prozesse, HOECHSTENS_GPU_PROZESSE))
    warnings.filterwarnings("ignore")
    alle_runden = aufbereiten(merkmale_laden())
    runden = alle_runden[alle_runden["driver"].isin(geeignete_fahrer(alle_runden))].reset_index(drop=True)
    tuning_rennen = tuning_rennen_waehlen(runden)
    print(f"{len(runden)} Runden, prozesse={prozesse}", flush=True)
    startzeit = time.perf_counter()
    ergebnis = {}

    def rechnen():
        if not ergebnis:
            ergebnis["pruefungen"], ergebnis["karte"] = pruefungen_rechnen(runden, tuning_rennen, prozesse)
        return ergebnis

    pruefungen = zwischengespeichert(ERGEBNISORDNER / "cnn_pruefungen.csv", lambda: rechnen()["pruefungen"])
    zwischengespeichert(ERGEBNISORDNER / "cnn_saliency.csv", lambda: rechnen()["karte"])
    print(f"\n{pruefungen.round(3).to_string()}\n({time.perf_counter() - startzeit:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prozesse", type=int, default=HOECHSTENS_GPU_PROZESSE)
    argumente = parser.parse_args()
    cnn_pruefungen_laufen(prozesse=argumente.prozesse)


if __name__ == "__main__":
    main()
