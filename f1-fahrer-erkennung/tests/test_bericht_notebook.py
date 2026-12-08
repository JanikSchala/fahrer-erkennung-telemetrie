"""Aufbau des Bericht-Notebooks notebooks/00_bericht.ipynb: Inhaltsverzeichnis, Rechnen nur hinter NEU_RECHNEN,
lückenlose Abbildungsnummern."""
import ast
import json
import re

import pytest

from src.konstanten import PROJEKTORDNER

BERICHT = PROJEKTORDNER / "notebooks" / "00_bericht.ipynb"
RECHENFUNKTIONEN = {"tuning_klassisch", "tuning_stufe_a", "stufe_a_laufen", "stufe_b_abschnitt", "stufe_c_laufen",
                    "interpretation_abschnitt", "tuning_cnn_laufen", "cnn_pruefungen_laufen", "verkehr_laufen",
                    "erweiterung_teil"}
KAPITEL = re.compile(r"^## (\d+|[A-Z]) (.+)$", re.MULTILINE)
VERZEICHNIS = re.compile(r"^- \[(\d+|[A-Z]) ([^\]]+)\]\(#", re.MULTILINE)


@pytest.fixture(scope="module")
def zellen():
    return json.loads(BERICHT.read_text(encoding="utf-8"))["cells"]


def _text(zelle):
    return "".join(zelle["source"])


def test_inhaltsverzeichnis_passt_zu_den_kapiteln(zellen):
    verzeichnis = next(_text(z) for z in zellen if z["cell_type"] == "markdown" and "Inhalt" in _text(z).split("\n")[0])
    kapitel = [treffer for z in zellen if z["cell_type"] == "markdown" for treffer in KAPITEL.findall(_text(z))]
    assert kapitel and VERZEICHNIS.findall(verzeichnis) == kapitel
    for nummer, _ in kapitel:                          # jede Überschrift hat den Anker, auf den das Verzeichnis zeigt
        assert f'<a id="kapitel-{nummer.lower()}"></a>' in "".join(_text(z) for z in zellen)


def _aufrufe_ausserhalb(baum):
    """Namen der Rechenfunktionen, die nicht innerhalb von `if NEU_RECHNEN:` aufgerufen werden."""
    gefunden = []

    def besuchen(knoten, geschuetzt):
        if isinstance(knoten, ast.If) and isinstance(knoten.test, ast.Name) and knoten.test.id == "NEU_RECHNEN":
            for kind in knoten.body:
                besuchen(kind, True)
            for kind in knoten.orelse:
                besuchen(kind, geschuetzt)
            return
        if isinstance(knoten, ast.Call):
            name = getattr(knoten.func, "id", getattr(knoten.func, "attr", None))
            if name in RECHENFUNKTIONEN and not geschuetzt:
                gefunden.append(name)
        for kind in ast.iter_child_nodes(knoten):
            besuchen(kind, geschuetzt)

    besuchen(baum, False)
    return gefunden


def test_rechnen_nur_hinter_neu_rechnen(zellen):
    assert _aufrufe_ausserhalb(ast.parse("if NEU_RECHNEN:\n    stufe_c_laufen()\nverkehr_laufen()")) == ["verkehr_laufen"]
    for zelle in zellen:
        if zelle["cell_type"] == "code":
            quelle = "\n".join(zeile for zeile in _text(zelle).split("\n") if not zeile.lstrip().startswith(("%", "!")))
            assert not _aufrufe_ausserhalb(ast.parse(quelle)), (zelle.get("id"), _text(zelle)[:200])


def test_abbildungsnummern_lueckenlos(zellen):
    gefunden = []
    for zelle in zellen:
        for ausgabe in zelle.get("outputs", []):
            abbildung = ausgabe.get("data", {}).get("application/vnd.plotly.v1+json")
            if abbildung:
                titel = abbildung.get("layout", {}).get("title", {})
                treffer = re.match(r"Abbildung (\d+|[A-Z])\.(\d+):", titel.get("text", "") if isinstance(titel, dict) else titel)
                if treffer:
                    gefunden.append((treffer.group(1), int(treffer.group(2))))
    if not gefunden:
        pytest.skip("Notebook noch nicht ausgeführt")
    je_kapitel = {}
    for kapitel_nummer, nummer in gefunden:
        je_kapitel.setdefault(kapitel_nummer, []).append(nummer)
    for kapitel_nummer, nummern in je_kapitel.items():
        assert nummern == list(range(1, len(nummern) + 1)), (kapitel_nummer, nummern)


def test_verweise_auf_abbildungen_gibt_es(zellen):
    marken = set()
    for zelle in zellen:
        for ausgabe in zelle.get("outputs", []):
            abbildung = ausgabe.get("data", {}).get("application/vnd.plotly.v1+json")
            if abbildung:
                titel = abbildung.get("layout", {}).get("title", {})
                marken |= set(re.findall(r"Abbildung (\w+\.\d+):", titel.get("text", "") if isinstance(titel, dict) else str(titel)))
    if not marken:
        pytest.skip("Notebook noch nicht ausgeführt")
    verweise = {verweis for z in zellen if z["cell_type"] == "markdown"
                for verweis in re.findall(r"Abbildung (\d+\.\d+)", _text(z))}
    assert verweise <= marken, sorted(verweise - marken)
