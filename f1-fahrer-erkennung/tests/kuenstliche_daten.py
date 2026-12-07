"""Künstliche Rundendaten im Format von merkmale_laden, mit einstellbarem Fahrer- und Teamsignal.

Jeder Fahrer und jedes Team bekommt einen festen Zufallsvektor. Eine Runde ist dann
Streckeneffekt + Rauschen + fahrersignal × Fahrervektor + teamsignal × Teamvektor.
So lässt sich in den Tests steuern, ob ein Modell den Fahrer oder nur das Team erkennen kann.
"""
import numpy as np
import pandas as pd

from src.konstanten import BESCHREIBENDE_SPALTEN, merkmalsspalten

STANDARD_TEAMS = {"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD")}


def kuenstliche_runden(anzahl_rennen=6, rennen_je_jahr=3, fahrer_je_team=None, runden_je_fahrer=20,
                       fahrersignal=1.0, teamsignal=0.0, wechsel=None, startwert=0) -> pd.DataFrame:
    """Rundentabelle mit Beschreibungsspalten und Merkmalen.

    wechsel ordnet einem Fahrer (neues Team, Nummer des ersten Rennens im neuen Team) zu,
    z. B. {"AAA": ("T2", 3)}. Die Reihenfolge der Zufallsaufrufe ist fest, damit die Tests
    bei gleichem startwert immer dieselben Daten sehen.
    """
    zufall = np.random.default_rng(startwert)
    teams = fahrer_je_team or STANDARD_TEAMS
    wechsel = wechsel or {}
    anzahl_merkmale = len(merkmalsspalten())
    alle_fahrer = [fahrer for fahrer_des_teams in teams.values() for fahrer in fahrer_des_teams]
    fahrervektor = {fahrer: zufall.normal(size=anzahl_merkmale) for fahrer in alle_fahrer}
    teamvektor = {team: zufall.normal(size=anzahl_merkmale) for team in teams}
    stammteam = {fahrer: team for team, fahrer_des_teams in teams.items() for fahrer in fahrer_des_teams}

    beschreibungen, merkmale = [], []
    for rennen in range(anzahl_rennen):
        jahr = 2022 + rennen // rennen_je_jahr
        rennnummer = rennen % rennen_je_jahr + 1
        rennkennung = f"{jahr}-{rennnummer:02d}"
        streckeneffekt = zufall.normal(scale=2.0, size=anzahl_merkmale)
        for fahrer in alle_fahrer:
            team = stammteam[fahrer]
            if fahrer in wechsel and rennen >= wechsel[fahrer][1]:
                team = wechsel[fahrer][0]
            for runde in range(runden_je_fahrer):
                merkmale_der_runde = (streckeneffekt + zufall.normal(size=anzahl_merkmale)
                                      + fahrersignal * fahrervektor[fahrer] + teamsignal * teamvektor[team])
                merkmale.append(merkmale_der_runde)
                beschreibungen.append(dict(
                    race_id=rennkennung, year=jahr, round=rennnummer, event=f"Race {rennen}",
                    driver=fahrer, team=team, lap_number=runde + 2,
                    lap_time_s=90 + zufall.normal(), compound=zufall.choice(["SOFT", "MEDIUM", "HARD"]),
                    tyre_life=float(zufall.integers(1, 30)), stint=float(zufall.integers(1, 4)),
                    sector1_s=30 + zufall.normal(), sector2_s=40 + zufall.normal(), sector3_s=20 + zufall.normal(),
                    trap_i1=230 + zufall.normal(), trap_i2=250 + zufall.normal(),
                    trap_fl=280 + zufall.normal(), trap_st=300 + zufall.normal(),
                    drs_open=zufall.uniform(0, 0.2)))
    runden = pd.DataFrame(beschreibungen, columns=list(BESCHREIBENDE_SPALTEN))
    runden = pd.concat([runden, pd.DataFrame(np.array(merkmale), columns=merkmalsspalten())], axis=1)
    runden["team_raw"] = runden["team"]
    return runden
