"""Tests für das Abgabe-Notebook (notebooks/ML_proF1_Schala_Janik.ipynb)."""
import nbformat
import pandas as pd
import pytest

from tests.abgabe_notebook import NOTEBOOK, funktionen_laden


@pytest.fixture(scope="module")
def nb():
    return funktionen_laden()


def test_zwischenspeicher_rechnet_einmal_und_liest_dann(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    aufrufe = []
    rechnen = lambda: aufrufe.append(1) or pd.DataFrame({"a": [1, 2]})
    assert nb["zwischenspeichern"]("x", rechnen)["a"].tolist() == [1, 2]
    assert nb["zwischenspeichern"]("x", rechnen)["a"].tolist() == [1, 2]
    assert len(aufrufe) == 1


def test_halb_geschriebene_datei_gilt_nicht_als_fertig(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})

    def bricht_ab():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        nb["zwischenspeichern"]("y", bricht_ab)
    assert not (tmp_path / "y.parquet").exists()


def test_neu_rechnen_ignoriert_den_zwischenspeicher(tmp_path):
    aufrufe = []
    rechnen = lambda: aufrufe.append(1) or pd.DataFrame({"a": [1]})
    funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})["zwischenspeichern"]("z", rechnen)
    funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})["zwischenspeichern"]("z", rechnen)
    assert len(aufrufe) == 1
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path), "ABGABE_NEU_RECHNEN": "1"})
    assert nb["NEU_RECHNEN"] is True
    nb["zwischenspeichern"]("z", rechnen)
    assert len(aufrufe) == 2


def test_probelauf_schreibt_nie_nach_results_abgabe(tmp_path):
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1", "ABGABE_PROJEKTORDNER": str(tmp_path)})
    assert nb["ERGEBNISORDNER"] == tmp_path / "results" / "abgabe_probelauf"
    nb = funktionen_laden({"ABGABE_PROJEKTORDNER": str(tmp_path)})
    assert nb["ERGEBNISORDNER"] == tmp_path / "results" / "abgabe"


def test_konstanten_wie_im_projekt(nb):
    import src.konstanten as k
    assert nb["merkmalsspalten"]() == k.merkmalsspalten()
    for name in ["SAISONS", "RASTERPUNKTE", "KANAELE", "KENNZAHLEN", "REIFENMISCHUNGEN", "ZUFALLSSTARTWERT",
                 "MINDESTRUNDEN_JE_FAHRER", "MINDESTSAISONS", "HOECHSTENS_RUNDEN_JE_FAHRER_UND_RENNEN"]:
        assert nb[name] == getattr(k, name)


def test_teamnamen_motorlieferant_und_rundenschwelle(nb):
    import src.auswertung as a
    import src.konstanten as k
    assert nb["MOTORLIEFERANT"] == a.MOTORLIEFERANT
    ohne_alt = {n: t for n, t in k.TEAMNAMEN_VEREINHEITLICHT.items()
                if n not in ("toro rosso", "force india", "racing point", "renault")}
    assert nb["TEAMNAMEN_VEREINHEITLICHT"] == ohne_alt
    assert nb["einheitlicher_teamname"]("Alfa Romeo") == "Sauber"
    assert nb["einheitlicher_teamname"]("Ferrari") == "Ferrari"
    assert nb["rundenschwelle"](300) == 300
    assert funktionen_laden({"ABGABE_PROBELAUF": "1"})["rundenschwelle"](300) == 60


def test_einstellungen_und_umgebung_wird_zurueckgesetzt(tmp_path):
    import os
    vorher = os.environ.get("OMP_NUM_THREADS")
    nb = funktionen_laden()
    assert (nb["PROZESSE"], nb["GPU_PROZESSE"]) == (9, 3)
    assert nb["PROBELAUF"] is False and nb["NEU_RECHNEN"] is False
    assert os.environ.get("OMP_NUM_THREADS") == vorher


def test_zwischenspeichern_legt_ordner_erst_beim_schreiben_an(tmp_path):
    ziel = tmp_path / "neu"
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(ziel)})
    assert not ziel.exists()
    nb["zwischenspeichern"]("q", lambda: pd.DataFrame({"a": [1]}))
    assert (ziel / "q.parquet").exists()


def test_notebook_importiert_nichts_aus_src():
    quelltext = "\n".join(z.source for z in nbformat.read(NOTEBOOK, as_version=4).cells if z.cell_type == "code")
    assert "from src" not in quelltext and "import src" not in quelltext
