"""Abgleich der Ergebnisse des Abgabe-Notebooks (results/abgabe/*.parquet) mit den bisherigen, getesteten
Ergebnissen (results/*.csv). Die Zeilen sind die Prüftabelle der Spec.

Aufruf: python -m scripts.abgabe_abgleich [neu-ordner] [alt-ordner]; Ausgabe: Tabelle Soll/Ist, Exit-Code 1,
wenn eine geprüfte Zeile fehlt oder außerhalb der Toleranz liegt.

Toleranz (in Prozentpunkten): 0,1 für LDA und Random Forest (gleiche Daten, Einstellungen, Startwerte), 1,5 für das
CNN (GPU rechnet nicht bitgenau).

Zusatzzeilen „… Fallzahl …“ (Toleranz 0, Einheit: Anzahl statt Punkte) prüfen, dass dieselben Fälle gerechnet wurden:
Stufe A (gerechnete und übersprungene Duelle), Stufe C (Zahl der Wechsel) und Stufe B LORO (Zahl der Klassen und der
übersprungenen Fahrer). Sonst könnte ein Lauf mit weniger Fällen zufällig innerhalb der Toleranz liegen. Jede Stufe-B-Datei
muss genau eine Zeile haben, sonst ist die Zeile nicht ok.

Bewusste Unterschiede zur alten Rechnung:
- Stufe C „neues Team“: Das Notebook bestimmt die Teamzuordnung je Rennen, die alte Rechnung nicht (betrifft bei den
  echten Wechseln fast nur Gasly). Die Zeilen werden berechnet und angezeigt, aber nicht geprüft (ok = „gewollt geändert“).
- Nicht in der Prüftabelle, daher hier nicht abgeglichen: (a) das Notebook filtert in den CNN-Prüfungen und der
  Interpretation Testrunden von Fahrern, die im Training fehlen (die alte Rechnung zählte sie fälschlich mit);
  (b) accuracy_in_team zählt im Notebook nur Kollegen, die das Modell kennt; Kontrollmodell, Kanal-Ablation und
  Kollegen je Rennen sind ebenfalls gewollt anders. Keine dieser Größen steht in der Prüftabelle.
- Das Notebook nennt die Saison-Teilung „saison“ (alt: „season“) und die teamrelative „teamrelativ“ (alt: „teamrel“).
"""
import sys
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd

PROJEKT = Path(__file__).resolve().parent.parent
ALT = PROJEKT / "results"
NEU = ALT / "abgabe"
GEWOLLT = "gewollt geändert"
MODELLE = ("lda", "forest", "cnn")
TOLERANZ = {"lda": 0.1, "forest": 0.1, "cnn": 1.5}


def _lesen(pfad: Path) -> pd.DataFrame | None:
    """Liest CSV oder Parquet; fehlende oder unlesbare Datei gibt None."""
    try:
        return pd.read_parquet(pfad) if pfad.suffix == ".parquet" else pd.read_csv(pfad)
    except Exception:
        return None


def _prozent(tabelle: pd.DataFrame | None, wert, skala: float = 100.0) -> float:
    """Wert aus einer Tabelle, mal skala (Punkte: 100, Anzahlen: 1); NaN, wenn Datei oder Spalte fehlt."""
    if tabelle is None:
        return np.nan
    try:
        return float(wert(tabelle)) * skala
    except Exception:
        return np.nan


def _eine_zeile(wert: Callable[[pd.DataFrame], float]) -> Callable[[pd.DataFrame], float]:
    """Stufe-B-Dateien haben genau eine Zeile; bei mehr oder weniger ist die Zeile nicht prüfbar (NaN)."""
    def rechnen(t: pd.DataFrame) -> float:
        if len(t) != 1:
            raise ValueError(f"{len(t)} Zeilen statt einer")
        return wert(t)
    return rechnen


def _je_modell(modell: str, t: pd.DataFrame) -> pd.DataFrame:
    return t[t.model == modell] if "model" in t else t


def _duelle(modell: str):
    """Mittel der Genauigkeit über die gerechneten Duelle (Status ok) einer Stufe-A-Datei."""
    return lambda t: _je_modell(modell, t).pipe(lambda u: u[u.status == "ok"].accuracy.mean())


def _anzahl_duelle(modell: str, gerechnet: bool):
    """Zahl der gerechneten (Status ok) oder übersprungenen Duelle einer Stufe-A-Datei."""
    def rechnen(t: pd.DataFrame) -> float:
        u = _je_modell(modell, t)
        return int((u.status == "ok").sum() if gerechnet else (u.status != "ok").sum())
    return rechnen


class Zeile(NamedTuple):
    groesse: str
    modell: str
    alt: str
    neu: str
    rechnen: Callable[[pd.DataFrame], float]
    geprueft: bool = True
    skala: float = 100.0            # Punkte (100) oder Anzahl (1)
    toleranz: float | None = None   # None: je Modell aus TOLERANZ


def _zeilen_definieren() -> list[Zeile]:
    """Alle Zeilen des Abgleichs: Prüftabelle der Spec plus die Fallzahlen."""
    zeilen = []
    for modus, neuer_name, titel in (("loro", "loro", "Stufe A LORO"), ("same_race_halves", "same_race_halves", "Stufe A Rennhälfte")):
        for m in MODELLE:
            alt, neu = f"stage_a_{modus}{'_cnn' if m == 'cnn' else ''}.csv", f"stufe_a_{neuer_name}_{m}.parquet"
            zeilen.append(Zeile(f"{titel}, Mittel der Duelle", m, alt, neu, _duelle(m)))
    for spalte, name in (("accuracy", "Fahrer"), ("team_accuracy", "Team"), ("top3", "Top-3")):
        for m in MODELLE:
            zeilen.append(Zeile(f"Stufe B LORO {name}", m, f"stage_b_loro_{m}.csv", f"stufe_b_loro_{m}.parquet",
                                _eine_zeile(lambda t, s=spalte: t[s].iloc[0])))
    for groesse, alt_teil, neu_teil in (("Stufe B Saison-Split", "season", "saison"), ("Stufe B LORO teamrelativ", "loro_teamrel", "teamrelativ")):
        for m in MODELLE:
            zeilen.append(Zeile(groesse, m, f"stage_b_{alt_teil}_{m}.csv", f"stufe_b_{neu_teil}_{m}.parquet",
                                _eine_zeile(lambda t: t.accuracy.iloc[0])))
    for groesse, spalte, geprueft in (("Stufe C als er selbst", "share_as_driver", True), ("Stufe C neues Team", "share_as_new_team_driver", False)):
        for m in MODELLE:
            zeilen.append(Zeile(groesse, m, f"stage_c_{m}.csv", f"stufe_c_{m}.parquet", lambda t, s=spalte: t[s].mean(), geprueft))
    # Fallzahlen (Toleranz 0)
    for m in MODELLE:
        alt_loro, neu_loro = f"stage_a_loro{'_cnn' if m == 'cnn' else ''}.csv", f"stufe_a_loro_{m}.parquet"
        alt_halb, neu_halb = f"stage_a_same_race_halves{'_cnn' if m == 'cnn' else ''}.csv", f"stufe_a_same_race_halves_{m}.parquet"
        zeilen.append(Zeile("Stufe A LORO Fallzahl gerechnete Duelle", m, alt_loro, neu_loro, _anzahl_duelle(m, True), skala=1.0, toleranz=0.0))
        zeilen.append(Zeile("Stufe A LORO Fallzahl übersprungene Duelle", m, alt_loro, neu_loro, _anzahl_duelle(m, False), skala=1.0, toleranz=0.0))
        zeilen.append(Zeile("Stufe A Rennhälfte Fallzahl gerechnete Duelle", m, alt_halb, neu_halb, _anzahl_duelle(m, True), skala=1.0, toleranz=0.0))
        zeilen.append(Zeile("Stufe C Fallzahl Wechsel", m, f"stage_c_{m}.csv", f"stufe_c_{m}.parquet", len, skala=1.0, toleranz=0.0))
        zeilen.append(Zeile("Stufe B LORO Fallzahl Klassen", m, f"stage_b_loro_{m}.csv", f"stufe_b_loro_{m}.parquet",
                            _eine_zeile(lambda t: t.n_classes.iloc[0]), skala=1.0, toleranz=0.0))
        zeilen.append(Zeile("Stufe B LORO Fallzahl übersprungene Fahrer", m, f"stage_b_loro_{m}.csv", f"stufe_b_loro_{m}.parquet",
                            _eine_zeile(lambda t: t.n_skipped.iloc[0]), skala=1.0, toleranz=0.0))
    return zeilen


def abgleich(neu: Path = NEU, alt: Path = ALT) -> pd.DataFrame:
    """Vergleicht Soll (alte CSV) und Ist (Notebook-Zwischenspeicher) in Prozentpunkten (Fallzahlen: Anzahl).
    Fehlende Dateien oder Spalten ergeben ist = NaN und ok = False, nie einen Absturz."""
    neu, alt = Path(neu), Path(alt)
    zeilen = []
    for z in _zeilen_definieren():
        soll = _prozent(_lesen(alt / z.alt), z.rechnen, z.skala)
        ist = _prozent(_lesen(neu / z.neu), z.rechnen, z.skala)
        differenz = ist - soll
        toleranz = TOLERANZ[z.modell] if z.toleranz is None else z.toleranz
        if z.geprueft:
            ok = bool(abs(differenz) <= toleranz + 1e-9)       # NaN-Vergleich ergibt False
        else:
            ok = GEWOLLT
        zeilen.append({"groesse": z.groesse, "modell": z.modell, "soll": soll, "ist": ist, "differenz": differenz,
                       "toleranz": toleranz, "ok": ok})
    return pd.DataFrame(zeilen, columns=["groesse", "modell", "soll", "ist", "differenz", "toleranz", "ok"])


def main(neu: Path = NEU, alt: Path = ALT) -> int:
    """Druckt die Tabelle; Rückgabe 1, wenn eine geprüfte Zeile nicht ok ist, sonst 0."""
    tabelle = abgleich(neu, alt)
    anzeige = tabelle.copy()
    for spalte in ("soll", "ist", "differenz", "toleranz"):
        anzeige[spalte] = [f"{w:.0f}" if "Fallzahl" in g else f"{w:.2f}" for g, w in zip(tabelle.groesse, tabelle[spalte])]
    print(anzeige.to_string(index=False))
    geprueft = tabelle[tabelle.ok != GEWOLLT]
    fehler = geprueft[geprueft.ok != True]  # noqa: E712
    print(f"\n{len(geprueft) - len(fehler)} von {len(geprueft)} geprüften Zeilen ok; "
          f"{len(tabelle) - len(geprueft)} gewollt geändert (nicht geprüft).")
    return 1 if len(fehler) else 0


if __name__ == "__main__":
    argumente = [Path(a) for a in sys.argv[1:3]]
    sys.exit(main(*argumente))
