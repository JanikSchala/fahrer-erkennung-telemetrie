"""Abgleich der Ergebnisse des Abgabe-Notebooks (results/abgabe/*.parquet) mit den bisherigen, getesteten
Ergebnissen (results/*.csv). Die Zeilen sind die Prüftabelle der Spec.

Aufruf: python -m scripts.abgabe_abgleich [neu-ordner] [alt-ordner]; Ausgabe: Tabelle Soll/Ist, Exit-Code 1,
wenn eine geprüfte Zeile fehlt oder außerhalb der Toleranz liegt.

Toleranz (in Prozentpunkten): 0,1 für LDA und Random Forest (gleiche Daten, Einstellungen, Startwerte), 1,5 für das
CNN (GPU rechnet nicht bitgenau).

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


def _prozent(tabelle: pd.DataFrame | None, wert) -> float:
    """Punkte (0–100) aus einer Tabelle; NaN, wenn Datei oder Spalte fehlt."""
    if tabelle is None:
        return np.nan
    try:
        return float(wert(tabelle)) * 100
    except Exception:
        return np.nan


def _duelle(modell: str, ordner_modus: str):
    """Mittel der Genauigkeit über die gerechneten Duelle (Status ok) einer Stufe-A-Datei."""
    def rechnen(t: pd.DataFrame) -> float:
        if "model" in t:
            t = t[t.model == modell]
        return t[t.status == "ok"].accuracy.mean()
    return rechnen


def _stufe_a(modus: str, neuer_name: str) -> list[tuple]:
    """Quellen je Modell: (modell, alte Datei, neue Datei, Rechenvorschrift). Alt: LDA/Forest in einer Datei, CNN eigene."""
    return [(m, f"stage_a_{modus}{'_cnn' if m == 'cnn' else ''}.csv", f"stufe_a_{neuer_name}_{m}.parquet", _duelle(m, modus))
            for m in MODELLE]


def _zeilen_definieren() -> list[tuple]:
    """(Größe, Modell, alte Datei, neue Datei, Rechenvorschrift, geprüft)."""
    zeilen = []
    for modell, alt, neu, f in _stufe_a("loro", "loro"):
        zeilen.append(("Stufe A LORO, Mittel der Duelle", modell, alt, neu, f, True))
    for modell, alt, neu, f in _stufe_a("same_race_halves", "same_race_halves"):
        zeilen.append(("Stufe A Rennhälfte, Mittel der Duelle", modell, alt, neu, f, True))
    for spalte, name in (("accuracy", "Fahrer"), ("team_accuracy", "Team"), ("top3", "Top-3")):
        for m in MODELLE:
            zeilen.append((f"Stufe B LORO {name}", m, f"stage_b_loro_{m}.csv", f"stufe_b_loro_{m}.parquet",
                           lambda t, s=spalte: t[s].iloc[0], True))
    for groesse, alt_teil, neu_teil in (("Stufe B Saison-Split", "season", "saison"), ("Stufe B LORO teamrelativ", "loro_teamrel", "teamrelativ")):
        for m in MODELLE:
            zeilen.append((groesse, m, f"stage_b_{alt_teil}_{m}.csv", f"stufe_b_{neu_teil}_{m}.parquet", lambda t: t.accuracy.iloc[0], True))
    for groesse, spalte, geprueft in (("Stufe C als er selbst", "share_as_driver", True), ("Stufe C neues Team", "share_as_new_team_driver", False)):
        for m in MODELLE:
            zeilen.append((groesse, m, f"stage_c_{m}.csv", f"stufe_c_{m}.parquet", lambda t, s=spalte: t[s].mean(), geprueft))
    return zeilen


def abgleich(neu: Path = NEU, alt: Path = ALT) -> pd.DataFrame:
    """Vergleicht Soll (alte CSV) und Ist (Notebook-Zwischenspeicher) in Prozentpunkten.
    Fehlende Dateien oder Spalten ergeben ist = NaN und ok = False, nie einen Absturz."""
    neu, alt = Path(neu), Path(alt)
    zeilen = []
    for groesse, modell, alt_datei, neu_datei, rechnen, geprueft in _zeilen_definieren():
        soll = _prozent(_lesen(alt / alt_datei), rechnen)
        ist = _prozent(_lesen(neu / neu_datei), rechnen)
        differenz = ist - soll
        toleranz = TOLERANZ[modell]
        if geprueft:
            ok = bool(abs(differenz) <= toleranz + 1e-9)       # NaN-Vergleich ergibt False
        else:
            ok = GEWOLLT
        zeilen.append({"groesse": groesse, "modell": modell, "soll": soll, "ist": ist, "differenz": differenz,
                       "toleranz": toleranz, "ok": ok})
    return pd.DataFrame(zeilen, columns=["groesse", "modell", "soll", "ist", "differenz", "toleranz", "ok"])


def main(neu: Path = NEU, alt: Path = ALT) -> int:
    """Druckt die Tabelle; Rückgabe 1, wenn eine geprüfte Zeile nicht ok ist, sonst 0."""
    tabelle = abgleich(neu, alt)
    print(tabelle.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    geprueft = tabelle[tabelle.ok != GEWOLLT]
    fehler = geprueft[geprueft.ok != True]  # noqa: E712
    print(f"\n{len(geprueft) - len(fehler)} von {len(geprueft)} geprüften Zeilen ok; "
          f"{len(tabelle) - len(geprueft)} gewollt geändert (nicht geprüft).")
    return 1 if len(fehler) else 0


if __name__ == "__main__":
    argumente = [Path(a) for a in sys.argv[1:3]]
    sys.exit(main(*argumente))
