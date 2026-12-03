import plotly.graph_objects as go
import plotly.io as pio

from src.plotting import COLORS, save, setup


def test_setup_sets_template_and_static_fallback():
    setup()
    assert pio.templates.default == "f1"
    assert "png" in pio.renderers.default          # GitLab zeigt nur das Bild


def test_save_writes_png(tmp_path):
    fig = go.Figure(go.Scatter(y=[1, 2, 3], line_color=COLORS[0]))
    path = save(fig, "test", directory=tmp_path)
    assert path.exists() and path.suffix == ".png" and path.stat().st_size > 1000
