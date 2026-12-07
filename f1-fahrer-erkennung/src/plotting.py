"""Einheitlicher Plotly-Stil für alle Notebooks."""
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from src.konstanten import ABBILDUNGSORDNER

# Feste Reihenfolge der Farben (farbfehlsichtig geprüft); Farbe folgt dem Fahrer, nicht dem Rang.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID_COLOR = "#191919", "#666666", "#e6e6e6"
X_LAP = "relative Rundendistanz"


def setup() -> None:
    """Plotly-Vorlage "f1" aktivieren; Notebooks zeigen interaktive Plots plus PNG für GitLab."""
    axis = dict(gridcolor=GRID_COLOR, zerolinecolor="#cccccc", linecolor="#cccccc",
                tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2))
    pio.templates["f1"] = go.layout.Template(layout=dict(
        font=dict(family="Helvetica, Arial, sans-serif", size=13, color=TEXT),
        colorway=COLORS, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=axis, yaxis=axis, hovermode="x unified",
        legend=dict(bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(l=60, r=20, t=60, b=50),
    ))
    pio.templates.default = "f1"
    pio.renderers.default = "plotly_mimetype+png"
    pio.renderers["png"].width, pio.renderers["png"].height = 1100, None
    pio.renderers["png"].scale = 1


def save(fig: go.Figure, name: str, directory: Path = ABBILDUNGSORDNER) -> Path:
    """Abbildung als PNG nach results/figures schreiben (für Bericht/Folien)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = Path(directory) / f"{name}.png"
    fig.write_image(path, width=fig.layout.width or 1100, height=fig.layout.height or 450, scale=2)
    return path
