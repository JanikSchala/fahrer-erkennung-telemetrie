"""Werkzeuge des Bericht-Notebooks: Modus, Abbildungsnummern, Prüfungen, Zahlenformat."""
import math
import os
import subprocess
import sys

import plotly.graph_objects as go
import pytest

from src.konstanten import PROJEKTORDNER

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _im_unterprozess(code, **umgebung):
    env = {k: v for k, v in os.environ.items() if k not in ("F1_ERGEBNISORDNER", "F1_PROBELAUF", "CNN_RAUCHTEST")}
    env.update(umgebung, PYTHONPATH=str(PROJEKTORDNER))
    return subprocess.run([sys.executable, "-c", code], cwd=PROJEKTORDNER / "notebooks", env=env,
                          capture_output=True, text=True)


def test_umgebung_je_modus():
    from src.bericht_modus import MODI, umgebung_fuer_modus
    assert MODI == ("lesen", "neu", "probelauf")
    # hier ist src.konstanten schon mit results/ geladen: lesen passt dazu, neu und probelauf nicht
    lesen = umgebung_fuer_modus("lesen")
    assert all(lesen[name] == "2" for name in THREADS)
    assert lesen["F1_ERGEBNISORDNER"] == "results" and lesen["F1_PROBELAUF"] == "0"
    with pytest.raises(ValueError):
        umgebung_fuer_modus("schnell")


def test_neu_und_probelauf_setzen_ordner_gpu_und_probelauf():
    ausgabe = _im_unterprozess(
        "from src.bericht_modus import umgebung_fuer_modus as u; "
        "n = u('neu', gpu='2'); p = u('probelauf', gpu='1'); "
        "print(n['F1_ERGEBNISORDNER'], n['F1_PROBELAUF'], n['CUDA_VISIBLE_DEVICES'], n['OMP_NUM_THREADS']); "
        "print(p['F1_ERGEBNISORDNER'], p['F1_PROBELAUF'], p['CUDA_VISIBLE_DEVICES'])")
    assert ausgabe.returncode == 0, ausgabe.stderr
    assert ausgabe.stdout.split("\n")[:2] == ["results/neu 0 2 2", "results/probelauf 1 1"]


def test_neu_nach_import_von_konstanten_ist_ein_fehler():
    # Review Focus 1: Einstellungszelle nach einem Lauf im Modus lesen erneut mit neu ausgeführt
    ausgabe = _im_unterprozess("import src.konstanten\nfrom src.bericht_modus import umgebung_fuer_modus\n"
                               "umgebung_fuer_modus('neu')")
    assert ausgabe.returncode != 0 and "RuntimeError" in ausgabe.stderr and "Kernel neu starten" in ausgabe.stderr


def test_modus_wirkt_auf_den_ergebnisordner():
    ausgabe = _im_unterprozess("import os\nfrom src.bericht_modus import umgebung_fuer_modus\n"
                               "os.environ.update(umgebung_fuer_modus('probelauf'))\n"
                               "import src.konstanten as k\nprint(k.ERGEBNISORDNER, k.probelauf())\n"
                               "os.environ.update(umgebung_fuer_modus('probelauf'))   # gleiche Zelle noch einmal: kein Fehler")
    assert ausgabe.returncode == 0, ausgabe.stderr
    assert ausgabe.stdout.strip() == f"{PROJEKTORDNER / 'results' / 'probelauf'} True"


def test_abbildungen_werden_je_kapitel_gezaehlt(monkeypatch):
    import src.bericht as bericht
    gespeichert = []
    monkeypatch.setattr(bericht, "speichern", lambda abbildung, name: gespeichert.append(name))
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: None)
    bericht.kapitel(2)
    assert bericht.abbildung_zeigen(go.Figure(), "runde", "Eine Runde") == "Abbildung 2.1"
    zweite = go.Figure()
    assert bericht.abbildung_zeigen(zweite, "umfang", "Umfang") == "Abbildung 2.2"
    assert zweite.layout.title.text == "Abbildung 2.2: Umfang"
    assert bericht.abbildung_zeigen(go.Figure(), "runde", "Eine Runde") == "Abbildung 2.1"   # Zelle erneut ausgeführt
    bericht.kapitel(3)
    assert bericht.abbildung_zeigen(go.Figure(), "regel", "Regel") == "Abbildung 3.1"
    assert gespeichert == ["bericht_02_01_runde", "bericht_02_02_umfang", "bericht_02_01_runde", "bericht_03_01_regel"]


def test_fehlendes_chrome_bricht_den_bericht_nicht_ab(monkeypatch, capsys):
    """Auf dem Server fehlt Chrome (Kaleido): Der PNG-Export und der png-Renderer scheitern. Der Bericht meldet das
    einmal, zeigt die Abbildungen interaktiv weiter und rechnet zu Ende."""
    import plotly.io as pio
    import src.bericht as bericht

    def ohne_chrome(abbildung, name):
        raise RuntimeError("Kaleido requires Google Chrome to be installed.")

    gezeigt = []
    monkeypatch.setattr(bericht, "speichern", ohne_chrome)
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: gezeigt.append(pio.renderers.default))
    monkeypatch.setattr(pio.renderers, "default", "plotly_mimetype+png")
    monkeypatch.setitem(bericht._zustand, "ohne_png", False)
    bericht.kapitel(2)
    assert bericht.abbildung_zeigen(go.Figure(), "runde", "Eine Runde") == "Abbildung 2.1"
    assert bericht.abbildung_zeigen(go.Figure(), "umfang", "Umfang") == "Abbildung 2.2"
    assert gezeigt == ["plotly_mimetype", "plotly_mimetype"]
    assert capsys.readouterr().out.count("Chrome") == 1


def test_abbildung_ohne_kapitel_ist_ein_fehler(monkeypatch):
    import src.bericht as bericht
    monkeypatch.setattr(bericht, "_zustand", {"kapitel": None, "nummern": {}})
    with pytest.raises(RuntimeError):
        bericht.abbildung_zeigen(go.Figure(), "x", "x")


def test_aussage_bricht_ab_ausser_im_probelauf(monkeypatch, capsys):
    from src.bericht import aussage
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    aussage(True, "stimmt")
    with pytest.raises(AssertionError, match="CNN vorn"):
        aussage(False, "CNN vorn")
    monkeypatch.setenv("F1_PROBELAUF", "1")                    # Review Focus 3
    aussage(False, "CNN vorn")
    assert "Probelauf: nicht geprüft: CNN vorn" in capsys.readouterr().out


def test_aussage_sammelt_im_modus_neu_und_bricht_erst_am_ende_ab(monkeypatch, capsys):
    """Im Modus neu soll eine gekippte Aussage den langen Lauf nicht mitten in den Rechnungen beenden: melden,
    sammeln, am Ende des Notebooks mit allen Meldungen abbrechen."""
    import src.bericht as bericht
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    monkeypatch.setattr(bericht, "_aussagen", {"sammeln": False, "geprueft": 0, "gekippt": []})
    bericht.aussagen_sammeln(True)
    bericht.aussage(False, "CNN vorn")
    bericht.aussage(True, "stimmt")
    bericht.aussage(False, "Team höher")
    assert "Aussage gekippt: CNN vorn" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="CNN vorn.*Team höher"):
        bericht.aussagen_abschliessen()


def test_aussagen_abschliessen_meldet_die_zahl_der_geprueften(monkeypatch, capsys):
    import src.bericht as bericht
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    monkeypatch.setattr(bericht, "_aussagen", {"sammeln": False, "geprueft": 0, "gekippt": []})
    bericht.aussage(True, "a")
    bericht.aussage(True, "b")
    bericht.aussagen_abschliessen()
    assert "Alle 2 geprüften Aussagen" in capsys.readouterr().out


def test_ergebnis_liest_und_nennt_fehlende_datei_und_skript(tmp_path, monkeypatch):
    import src.bericht as bericht
    monkeypatch.setattr(bericht, "ERGEBNISORDNER", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"stage_b_loro_lda\.csv.*scripts\.rechne_stufe_b"):   # Review Focus 2
        bericht.ergebnis("stage_b_loro_lda.csv")
    (tmp_path / "stage_b_loro_lda.csv").write_text("accuracy\n0.45\n")
    assert bericht.ergebnis("stage_b_loro_lda.csv")["accuracy"].iloc[0] == 0.45


def test_quelltext_des_cnn_laedt_kein_torch():
    # Review Focus 5: Laptop ohne torch zeigt den Quelltext trotzdem
    ausgabe = _im_unterprozess("import sys\n"
                               "from src.bericht import quelltext\nfrom src.cnn import CnnKlassifikator, _netz_bauen\n"
                               "print(quelltext(CnnKlassifikator).data[:40]); quelltext(_netz_bauen)\n"
                               "print('torch geladen' if 'torch' in sys.modules else 'ohne torch')")
    assert ausgabe.returncode == 0, ausgabe.stderr
    assert "```python" in ausgabe.stdout and "class CnnKlassifikator" in ausgabe.stdout
    assert ausgabe.stdout.strip().endswith("ohne torch")


def test_prozent_im_deutschen_format():
    from src.bericht import prozent
    assert prozent(0.4523) == "45,2 %"
    assert prozent(0.5, 0) == "50 %"
    assert prozent(math.nan) == "–"


def test_zahl_mit_tausenderpunkt():
    from src.bericht import zahl
    assert zahl(34204) == "34.204"
    assert zahl(375.4) == "375"
    assert zahl(1.234, 2) == "1,23"
    assert zahl(math.nan) == "–"


def test_quelltext_ausschnitt_zeigt_nur_den_eintrag():
    from src.bericht import quelltext
    from src.modelle import modelle_erzeugen
    text = quelltext(modelle_erzeugen, ausschnitt='"lda":').data
    assert text.startswith("```python\n") and text.endswith("```")
    zeilen = text.strip("`").removeprefix("python\n").rstrip("\n").split("\n")
    assert zeilen[0].lstrip().startswith('"lda": make_pipeline(StandardScaler(), PCA(')
    assert "LinearDiscriminantAnalysis(solver=\"svd\")" in zeilen[-1] and len(zeilen) == 2
    assert all(not zeile.startswith("        ") or zeile.startswith(" ") for zeile in zeilen)
    assert zeilen[0].startswith('"lda"')                      # Einzug entfernt
    with pytest.raises(ValueError):
        quelltext(modelle_erzeugen, ausschnitt='"gibt_es_nicht":')


def test_spanne_nennt_von_bis_und_fasst_gleiche_grenzen_zusammen():
    from src.bericht import spanne
    assert spanne([0.07, 0.15, 0.11]) == "7 % bis 15 %"
    assert spanne([0.051, 0.049]) == "5 %"
    assert spanne([0.195, 0.204], stellen=1) == "19,5 % bis 20,4 %"
