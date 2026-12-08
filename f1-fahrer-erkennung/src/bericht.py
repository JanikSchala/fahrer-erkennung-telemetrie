"""Werkzeuge des Bericht-Notebooks (notebooks/00_bericht.ipynb): nummerierte Abbildungen, geprüfte Aussagen,
Ergebnisse lesen, Quelltext zeigen, Zahlen im deutschen Format."""
import inspect
import math

import pandas as pd
import plotly.graph_objects as go
from IPython.display import Markdown

from src.abbildungen import speichern
from src.ergebnisse import vorhanden_oder_fehler
from src.konstanten import ERGEBNISORDNER, probelauf

_zustand = {"kapitel": None, "nummern": {}}


def kapitel(nummer: int) -> None:
    """Ab hier zählen die Abbildungen im Kapitel `nummer` wieder ab 1."""
    _zustand.update(kapitel=nummer, nummern={})


def abbildung_zeigen(abbildung: go.Figure, name: str, titel: str) -> str:
    """Abbildung mit dem Titel „Abbildung K.N: titel“ zeigen und als results/figures/bericht_KK_NN_<name>.png
    speichern; gibt „Abbildung K.N“ zurück. Wird dieselbe Abbildung (gleicher Name) erneut gezeigt, behält sie
    ihre Nummer."""
    if _zustand["kapitel"] is None:
        raise RuntimeError("Vor der ersten Abbildung kapitel(n) aufrufen.")
    nummern = _zustand["nummern"]
    nummer = nummern.setdefault(name, len(nummern) + 1)
    marke = f"Abbildung {_zustand['kapitel']}.{nummer}"
    abbildung.update_layout(title=f"{marke}: {titel}")
    speichern(abbildung, f"bericht_{_zustand['kapitel']:02d}_{nummer:02d}_{name}")
    abbildung.show()
    return marke


def aussage(bedingung: bool, meldung: str) -> None:
    """Prüft eine Aussage des Textes an den Ergebnissen. Stimmt sie nicht, bricht das Notebook ab; im Probelauf
    (ausgedünnte Daten, Zahlen ohne Bedeutung) wird es nur gemeldet."""
    if bedingung:
        return
    if probelauf():
        print(f"Probelauf: nicht geprüft: {meldung}")
        return
    raise AssertionError(meldung)


def ergebnis(datei: str) -> pd.DataFrame:
    """Ergebnis-CSV aus dem Ergebnisordner; fehlt sie, ein Fehler mit dem Skript, das sie schreibt."""
    vorhanden_oder_fehler(datei, ergebnisordner=ERGEBNISORDNER)
    return pd.read_csv(ERGEBNISORDNER / datei)


def quelltext(objekt) -> Markdown:
    """Quelltext einer Funktion oder Klasse als Codeblock (ohne sie auszuführen)."""
    return Markdown(f"```python\n{inspect.getsource(objekt)}```")


def prozent(wert: float, stellen: int = 1) -> str:
    """0.4523 → „45,2 %“; NaN → „–“."""
    if wert is None or (isinstance(wert, float) and math.isnan(wert)):
        return "–"
    return f"{wert * 100:.{stellen}f}".replace(".", ",") + " %"


def zahl(wert: float, stellen: int = 0) -> str:
    """34204 → „34.204“, 1.234 mit stellen=2 → „1,23“; NaN → „–“."""
    if wert is None or (isinstance(wert, float) and math.isnan(wert)):
        return "–"
    return f"{wert:,.{stellen}f}".replace(",", "_").replace(".", ",").replace("_", ".")
