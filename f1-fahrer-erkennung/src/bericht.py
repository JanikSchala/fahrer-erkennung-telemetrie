"""Werkzeuge des Bericht-Notebooks (notebooks/00_bericht.ipynb): nummerierte Abbildungen, geprüfte Aussagen,
Ergebnisse lesen, Quelltext zeigen, Zahlen im deutschen Format."""
import inspect
import textwrap
import math

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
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
    try:
        speichern(abbildung, f"bericht_{_zustand['kapitel']:02d}_{nummer:02d}_{name}")
    except RuntimeError:                                  # kein Chrome für Kaleido (z. B. auf dem Server)
        if not _zustand.get("ohne_png"):
            print("Hinweis: Chrome fehlt, die Abbildungen werden nicht als PNG gespeichert und nur interaktiv gezeigt.")
        _zustand["ohne_png"] = True
        pio.renderers.default = "plotly_mimetype"
    abbildung.show()
    return marke


_aussagen = {"sammeln": False, "geprueft": 0, "gekippt": []}


def aussagen_sammeln(an: bool) -> None:
    """Im Modus neu: gekippte Aussagen nur melden und sammeln, damit der lange Lauf alle Rechnungen beendet;
    aussagen_abschliessen() bricht am Ende mit allen Meldungen ab."""
    _aussagen["sammeln"] = an


def aussage(bedingung: bool, meldung: str) -> None:
    """Prüft eine Aussage des Textes an den Ergebnissen. Stimmt sie nicht, bricht das Notebook ab; im Probelauf
    (ausgedünnte Daten, Zahlen ohne Bedeutung) wird es nur gemeldet, im Modus neu gemeldet und gesammelt."""
    _aussagen["geprueft"] += 1
    if bedingung:
        return
    if probelauf():
        print(f"Probelauf: nicht geprüft: {meldung}")
        return
    if _aussagen["sammeln"]:
        print(f"Aussage gekippt: {meldung}")
        _aussagen["gekippt"].append(meldung)
        return
    raise AssertionError(meldung)


def aussagen_abschliessen() -> None:
    """Letzte Zelle des Berichts: bricht ab, wenn im Modus neu Aussagen gekippt sind; sonst eine Zeile Bilanz."""
    if _aussagen["gekippt"]:
        raise AssertionError(f"{len(_aussagen['gekippt'])} Aussagen des Textes stimmen nicht mehr mit den neuen "
                             f"Ergebnissen: " + "; ".join(_aussagen["gekippt"]))
    if probelauf():
        print(f"Probelauf: {_aussagen['geprueft']} Aussagen durchlaufen (Zahlen ohne Bedeutung).")
    else:
        print(f"Alle {_aussagen['geprueft']} geprüften Aussagen des Textes stimmen mit den Ergebnissen überein.")


def ergebnis(datei: str) -> pd.DataFrame:
    """Ergebnis-CSV aus dem Ergebnisordner; fehlt sie, ein Fehler mit dem Skript, das sie schreibt."""
    vorhanden_oder_fehler(datei, ergebnisordner=ERGEBNISORDNER)
    return pd.read_csv(ERGEBNISORDNER / datei)


def quelltext(objekt, ausschnitt: str | None = None) -> Markdown:
    """Quelltext einer Funktion oder Klasse als Codeblock (ohne sie auszuführen).

    Mit `ausschnitt` nur die Anweisung, die in der Zeile mit diesem Text beginnt, bis ihre Klammern geschlossen
    sind (z. B. ein Eintrag aus modelle_erzeugen), ohne den gemeinsamen Einzug."""
    text = inspect.getsource(objekt)
    if ausschnitt is not None:
        zeilen = text.split("\n")
        anfang = next((nummer for nummer, zeile in enumerate(zeilen) if ausschnitt in zeile), None)
        if anfang is None:
            raise ValueError(f"{ausschnitt!r} steht nicht im Quelltext von {objekt.__qualname__}")
        offen, ende = 0, anfang
        for ende in range(anfang, len(zeilen)):
            code = zeilen[ende].split("#")[0]
            offen += sum(code.count(zeichen) for zeichen in "([{") - sum(code.count(zeichen) for zeichen in ")]}")
            if offen <= 0:
                break
        text = textwrap.dedent("\n".join(zeilen[anfang:ende + 1])).rstrip(",") + "\n"
    return Markdown(f"```python\n{text}```")


def prozent(wert: float, stellen: int = 1) -> str:
    """0.4523 → „45,2 %“; NaN → „–“."""
    if wert is None or (isinstance(wert, float) and math.isnan(wert)):
        return "–"
    return f"{wert * 100:.{stellen}f}".replace(".", ",") + " %"


def spanne(werte, stellen: int = 0) -> str:
    """Kleinster bis größter Wert als Prozent („7 % bis 15 %“); gerundet gleich nur einer („5 %“)."""
    werte = [wert for wert in werte if not (isinstance(wert, float) and math.isnan(wert))]
    unten, oben = prozent(min(werte), stellen), prozent(max(werte), stellen)
    return unten if unten == oben else f"{unten} bis {oben}"


def zahl(wert: float, stellen: int = 0) -> str:
    """34204 → „34.204“, 1.234 mit stellen=2 → „1,23“; NaN → „–“."""
    if wert is None or (isinstance(wert, float) and math.isnan(wert)):
        return "–"
    return f"{wert:,.{stellen}f}".replace(",", "_").replace(".", ",").replace("_", ".")
