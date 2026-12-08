"""Einheitlicher Plotly-Stil für alle Notebooks und das Speichern der Abbildungen."""
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from src.fahrer_rang import GRUPPEN, RANGDATEI, fahrer_rang_laden
from src.konstanten import ABBILDUNGSORDNER

# Feste Reihenfolge der Farben (auf Farbfehlsichtigkeit geprüft); die Farbe folgt dem Fahrer, nicht dem Rang.
FARBEN = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Farbe nach Rang des Fahrers (mittlerer Endstand 2022 bis 2025, src/fahrer_rang.py); gilt in allen Notebooks gleich.
GRUPPENFARBEN = {"Top 5": "#0b3d91", "Top 10": "#6ea8e6", "Rest": "#b3b3b3"}
TEXTFARBE, TEXTFARBE_HELL, GITTERFARBE = "#191919", "#666666", "#e6e6e6"
ACHSE_RUNDE = "relative Rundendistanz"


def stil_einrichten() -> None:
    """Plotly-Vorlage "f1" einschalten; die Notebooks zeigen interaktive Plots und zusätzlich ein PNG für GitLab."""
    achse = dict(gridcolor=GITTERFARBE, zerolinecolor="#cccccc", linecolor="#cccccc",
                 tickfont=dict(color=TEXTFARBE_HELL), title_font=dict(color=TEXTFARBE_HELL))
    pio.templates["f1"] = go.layout.Template(layout=dict(
        font=dict(family="Helvetica, Arial, sans-serif", size=13, color=TEXTFARBE),
        colorway=FARBEN, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=achse, yaxis=achse, hovermode="x unified",
        legend=dict(bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=60, r=20, t=60, b=50),
    ))
    pio.templates.default = "f1"
    pio.renderers.default = "plotly_mimetype+png"
    pio.renderers["png"].width, pio.renderers["png"].height = 1100, None
    pio.renderers["png"].scale = 1


def speichern(abbildung: go.Figure, name: str, ordner: Path = ABBILDUNGSORDNER) -> Path:
    """Abbildung als PNG nach results/figures schreiben (für Bericht und Folien)."""
    ordner.mkdir(parents=True, exist_ok=True)
    pfad = Path(ordner) / f"{name}.png"
    abbildung.write_image(pfad, width=abbildung.layout.width or 1100, height=abbildung.layout.height or 450, scale=2)
    return pfad


def fahrer_farben(fahrer, rang_datei: Path = RANGDATEI) -> list[str]:
    """Gruppenfarbe je Fahrer (Top 5, Top 10, Rest); Fahrer ohne Rang zählen zum Rest."""
    gruppe_von = fahrer_rang_laden(rang_datei).set_index("driver")["gruppe"].to_dict()
    return [GRUPPENFARBEN[gruppe_von.get(name, list(GRUPPEN)[-1])] for name in fahrer]
