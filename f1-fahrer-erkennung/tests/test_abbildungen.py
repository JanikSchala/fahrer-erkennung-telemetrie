"""Tests für src/abbildungen.py: Plotly-Vorlage und PNG-Export."""
import plotly.graph_objects as go
import plotly.io as pio

from src.abbildungen import FARBEN, speichern, stil_einrichten


def test_stil_einrichten_setzt_vorlage_und_png_ersatzbild():
    stil_einrichten()
    assert pio.templates.default == "f1"
    assert "png" in pio.renderers.default          # GitLab zeigt nur das Bild


def test_speichern_schreibt_ein_png(tmp_path):
    abbildung = go.Figure(go.Scatter(y=[1, 2, 3], line_color=FARBEN[0]))
    pfad = speichern(abbildung, "test", ordner=tmp_path)
    assert pfad.exists() and pfad.suffix == ".png" and pfad.stat().st_size > 1000


def test_stil_einrichten_schreibt_zahlen_mit_dezimalkomma():
    import plotly.io as pio
    stil_einrichten()
    assert pio.templates["f1"].layout.separators == ",."
