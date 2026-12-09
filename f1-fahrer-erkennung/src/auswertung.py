"""Auswertungen der fertigen Ergebnisse, die die Notebooks 02 bis 06 und das Bericht-Notebook gemeinsam nutzen.

Hier wird nichts Teures gerechnet und nichts gespeichert: Die Funktionen lesen Runden, Vorhersagen oder die CSVs
aus dem Ergebnisordner und geben Tabellen zurück. Was davon gespeichert wird, entscheidet das Notebook.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.aufbereitung import merkmalsmatrix, rasterpunkte_von
from src.konstanten import ERGEBNISORDNER, ZUFALLSSTARTWERT, merkmalsspalten, rundenschwelle
from src.stufe_a import _duell_aufteilen, stufe_a_zusammenfassen, teamkollegen_paare

MODI_STUFE_A = ("same_race_halves", "loro")
MODELLE_STUFE_C = {"logreg_l1": "L1-Regression", "logreg_l2": "L2-Regression", "lda": "LDA",
                   "forest": "Random Forest", "cnn": "1D-CNN"}
# Motorlieferant je Team (vereinheitlichte Teamnamen 2022 bis 2025)
MOTORLIEFERANT = {"Mercedes": "Mercedes", "McLaren": "Mercedes", "Aston Martin": "Mercedes", "Williams": "Mercedes",
                  "Ferrari": "Ferrari", "Haas F1 Team": "Ferrari", "Sauber": "Ferrari", "Alpine": "Renault",
                  "Red Bull Racing": "Honda/RBPT", "Racing Bulls": "Honda/RBPT"}


def nachbar_im_selben_rennen(runden: pd.DataFrame, merkmalsnamen: list[str], stichprobe: int = 1000,
                             startwert: int = 42) -> dict[str, float]:
    """Anteil der Stichprobenrunden, deren ähnlichste andere Runde (standardisierte Merkmale) aus demselben
    Rennen stammt ("rennen") bzw. vom selben Fahrer im selben Rennen ("fahrer_und_rennen"). Hoch heißt: Runden
    eines Rennens ähneln sich, eine zufällige Teilung wäre ein Datenleck."""
    standardisiert = StandardScaler().fit_transform(runden[merkmalsnamen].to_numpy())
    auswahl = np.random.default_rng(startwert).choice(len(runden), min(stichprobe, len(runden)), replace=False)
    _, nachbarn = NearestNeighbors(n_neighbors=2).fit(standardisiert).kneighbors(standardisiert[auswahl])
    naechste = nachbarn[:, 1]
    gleiches_rennen = runden["race_id"].to_numpy()[auswahl] == runden["race_id"].to_numpy()[naechste]
    gleicher_fahrer = runden["driver"].to_numpy()[auswahl] == runden["driver"].to_numpy()[naechste]
    return {"rennen": float(gleiches_rennen.mean()), "fahrer_und_rennen": float((gleiches_rennen & gleicher_fahrer).mean())}


def stufe_a_zusammenfassung(ergebnisordner: Path = ERGEBNISORDNER) -> pd.DataFrame:
    """Zusammenfassung je Modell und Modus aus stage_a_<modus>.csv und stage_a_<modus>_cnn.csv (Spalten wie
    stufe_a_zusammenfassen, dazu model)."""
    teile = []
    for modus in MODI_STUFE_A:
        tabelle = pd.concat([pd.read_csv(Path(ergebnisordner) / f"stage_a_{modus}{endung}.csv") for endung in ("", "_cnn")],
                            ignore_index=True)
        teile.append(stufe_a_zusammenfassen(tabelle, modus))
    return pd.concat(teile).reset_index()


def baum_tiefe_eins(runden: pd.DataFrame, tuning_rennen: list[str]) -> list[str]:
    """Je LORO-Duell (ohne Tuning-Rennen) das Merkmal, an dem ein Entscheidungsbaum der Tiefe 1 die beiden
    Teamkollegen trennt."""
    merkmale = merkmalsmatrix(runden)
    spaltennamen = np.array(merkmalsspalten(rasterpunkte_von(runden)))
    rennen, fahrer, rundennummern = (runden[spalte].to_numpy() for spalte in ("race_id", "driver", "lap_number"))
    duelle = teamkollegen_paare(runden)
    gemeinsame_rennen = defaultdict(set)
    for duell in duelle:
        gemeinsame_rennen[(duell.jahr, duell.team, duell.fahrer_a, duell.fahrer_b)].add(duell.rennen)
    gewaehlt = []
    for duell in duelle:
        if duell.rennen in set(tuning_rennen):
            continue
        aufteilung = _duell_aufteilen(duell, rennen, fahrer, rundennummern, "loro", dict(gemeinsame_rennen))
        if isinstance(aufteilung, str):                # übersprungen, z. B. zu wenige gemeinsame Rennen
            continue
        training, _ = aufteilung
        baum = DecisionTreeClassifier(max_depth=1, random_state=ZUFALLSSTARTWERT).fit(merkmale[training], fahrer[training])
        gewaehlt.append(str(spaltennamen[baum.tree_.feature[0]]))
    return gewaehlt


def haupt_team(runden: pd.DataFrame) -> pd.Series:
    """Je Fahrer das Team mit den meisten Runden."""
    return runden.groupby("driver")["team"].agg(lambda teams: teams.value_counts().idxmax())


def verwechslungen(vorhersagen: pd.DataFrame, runden: pd.DataFrame, fahrer: list[str]) -> pd.DataFrame:
    """Kreuztabelle wahrer Fahrer (Zeilen) gegen vorhergesagten Fahrer (Spalten), die Fahrer nach Haupt-Team
    sortiert (häufigstes Team, bei Gleichstand das alphabetisch erste)."""
    team = runden[runden["driver"].isin(fahrer)].groupby("driver")["team"].agg(lambda teams: teams.mode().iloc[0])
    reihenfolge = team.sort_values().index.tolist()
    return pd.crosstab(vorhersagen["driver"], vorhersagen["pred"]).reindex(index=reihenfolge, columns=reihenfolge,
                                                                           fill_value=0)


def rest_aufteilen(wechsel, runden: pd.DataFrame, modellnamen: dict[str, str] = MODELLE_STUFE_C,
                   teams: pd.Series | None = None) -> dict:
    """Wohin gehen die Vorhersagen eines Wechsels, die weder ihn noch das neue Team noch den alten Kollegen nennen?

    wechsel ist eine Zeile aus stage_c_<modell>.csv (mit label). Aufgeteilt wird auf frühere Fahrer des neuen Teams,
    Fahrer mit demselben Motorlieferanten und die übrigen; dazu der Anteil, den man bei gleich verteilten
    Fehlern erwarten würde. teams: Haupt-Team je Fahrer (sonst aus runden).
    """
    teams = haupt_team(runden) if teams is None else teams
    vorhersagen_je_fahrer = {kuerzel: int(anzahl) for kuerzel, anzahl
                             in (eintrag.split(":") for eintrag in wechsel.pred_counts.split())}
    gesamt = sum(vorhersagen_je_fahrer.values())
    neuer_abschnitt = ((runden["driver"] == wechsel.driver) & (runden["team"] == wechsel.new_team)
                       & (runden["race_id"] >= wechsel.first_new_race))
    runden_je_fahrer = runden.loc[~neuer_abschnitt, "driver"].value_counts()
    klassen = set(runden_je_fahrer.index[runden_je_fahrer >= rundenschwelle(100)])        # Fahrer im Training dieses Wechsels
    benannt = {wechsel.driver} | set(str(wechsel.new_team_drivers).split()) | set(str(wechsel.old_team_mates).split())
    uebrige = klassen - benannt
    fruehere = set(runden.loc[runden["team"] == wechsel.new_team, "driver"]) & uebrige
    gleicher_lieferant = {kuerzel for kuerzel in uebrige - fruehere
                          if MOTORLIEFERANT[teams[kuerzel]] == MOTORLIEFERANT[wechsel.new_team]}

    def anteil(gruppe):
        return sum(vorhersagen_je_fahrer.get(kuerzel, 0) for kuerzel in gruppe) / gesamt

    return {"Modell": modellnamen[wechsel.model], "Wechsel": wechsel.label, "Lieferant": MOTORLIEFERANT[wechsel.new_team],
            "neues Team (Testrennen)": wechsel.share_as_new_team_driver,
            "frühere Fahrer des neuen Teams": anteil(fruehere),
            "gleicher Motorlieferant": anteil(gleicher_lieferant),
            "übrige Fahrer": anteil(uebrige - fruehere - gleicher_lieferant),
            "erwartet frühere": wechsel.share_other * len(fruehere) / len(uebrige),
            "erwartet Lieferant": wechsel.share_other * len(gleicher_lieferant) / len(uebrige),
            "frühere": " ".join(sorted(fruehere)), "Lieferant-Fahrer": " ".join(sorted(gleicher_lieferant))}


def stufe_c_tabellen(runden: pd.DataFrame, ergebnisordner: Path = ERGEBNISORDNER,
                     modellnamen: dict[str, str] = MODELLE_STUFE_C) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stufe C aller vorhandenen Modelle (wie stage_c.csv, mit label „Kürzel: alt → neu“) und die Aufteilung des
    Rests je Wechsel (wie stage_c_rest.csv, mit „Auto insgesamt“ und model)."""
    modelle = [modell for modell in modellnamen if (Path(ergebnisordner) / f"stage_c_{modell}.csv").exists()]
    ergebnisse = pd.concat([pd.read_csv(Path(ergebnisordner) / f"stage_c_{modell}.csv") for modell in modelle],
                           ignore_index=True).drop(columns="seconds", errors="ignore")
    ergebnisse["label"] = ergebnisse["driver"] + ": " + ergebnisse["old_team"] + " → " + ergebnisse["new_team"]
    teams = haupt_team(runden)
    rest = pd.DataFrame([rest_aufteilen(wechsel, runden, modellnamen, teams) for wechsel in ergebnisse.itertuples()])
    rest["Auto insgesamt"] = rest[["neues Team (Testrennen)", "frühere Fahrer des neuen Teams",
                                   "gleicher Motorlieferant"]].sum(axis=1)
    return ergebnisse, rest.assign(model=ergebnisse["model"].to_numpy())


def teamduelle_nach_rang(vorhersagen: pd.DataFrame, rang: pd.Series) -> pd.DataFrame:
    """Je Saison und Team mit genau zwei Fahrern verschiedenen Rangs: Erkennungsrate und Runden des besser und des
    schlechter Platzierten. rang: mittlerer Endstand je Fahrer (kleiner ist besser)."""
    richtig = vorhersagen["pred"] == vorhersagen["driver"]
    je_saison = (richtig.groupby([vorhersagen["year"], vorhersagen["team"], vorhersagen["driver"]]).agg(["mean", "size"])
                 .set_axis(["rate", "runden"], axis=1).reset_index())
    je_saison["rang"] = je_saison["driver"].map(rang)
    paare = []
    for (jahr, team), gruppe in je_saison.groupby(["year", "team"]):
        if len(gruppe) != 2 or gruppe["rang"].nunique() != 2:
            continue
        besser, schlechter = gruppe.sort_values("rang").itertuples(index=False)
        paare.append({"jahr": jahr, "team": team, "besser": besser.driver, "schlechter": schlechter.driver,
                      "Duell": f"{besser.driver} gegen {schlechter.driver} ({team} {jahr})",
                      "rate_besser": besser.rate, "rate_schlechter": schlechter.rate,
                      "runden_besser": besser.runden, "runden_schlechter": schlechter.runden,
                      "besser_platzierter_vorn": besser.rate > schlechter.rate,
                      "Unterschied": besser.rate - schlechter.rate, "mehr_runden": besser.runden > schlechter.runden})
    return pd.DataFrame(paare)
