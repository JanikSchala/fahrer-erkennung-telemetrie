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


LESEFUNKTIONEN = {"ergebnis", "vorhersagen_laden", "modell_zeigen", "tuningtabelle", "tuningpunkte", "stufe_c_tabellen",
                  "beste_einstellung", "cnn_mit_besten_einstellungen", "gewaehlte_einstellungen"}


def _liest_ergebnisse(quelle):
    """Ruft die Zelle außerhalb von Funktions- und Klassendefinitionen eine Funktion auf, die Ergebnisdateien liest?"""
    for anweisung in ast.parse(quelle).body:
        if isinstance(anweisung, (ast.FunctionDef, ast.ClassDef)):
            continue
        for knoten in ast.walk(anweisung):
            if isinstance(knoten, ast.Call) and getattr(knoten.func, "id", None) in LESEFUNKTIONEN:
                return True
    return False


def test_rechenzelle_vor_dem_lesen_im_kapitel(zellen):
    """Im Modus neu/probelauf ist der Ergebnisordner anfangs leer: Keine Zelle eines Kapitels darf Ergebnisse lesen,
    bevor die Rechenzelle des Kapitels gelaufen ist."""
    kapitel = {}
    for zelle in zellen:
        treffer = re.match(r"k(\d+)-", zelle.get("id", ""))
        if zelle["cell_type"] == "code" and treffer:
            kapitel.setdefault(int(treffer.group(1)), []).append(zelle)
    zu_frueh = []
    for nummer, code_zellen in kapitel.items():
        rechnen = [i for i, z in enumerate(code_zellen) if "if NEU_RECHNEN" in _text(z)]
        if rechnen:
            zu_frueh += [z["id"] for z in code_zellen[:rechnen[0]] if _liest_ergebnisse(_text(z))]
    assert not zu_frueh, f"lesen vor der Rechenzelle: {zu_frueh}"


def test_aussagen_werden_im_modus_neu_gesammelt_und_am_ende_geprueft(zellen):
    code_zellen = [_text(z) for z in zellen if z["cell_type"] == "code"]
    assert any('aussagen_sammeln(MODUS == "neu")' in quelle for quelle in code_zellen)
    assert code_zellen[-1].strip() == "aussagen_abschliessen()"


def test_bericht_braucht_keine_aufbereiteten_daten_aus_notebook_02(zellen):
    """data/prepared.parquet ist nicht im Repository; der Bericht bereitet wie Kapitel 3 selbst aus data/features auf."""
    quelle = "".join(_text(z) for z in zellen if z["cell_type"] == "code")
    assert "AUFBEREITETE_DATEN" not in quelle and "prepared.parquet" not in quelle


@pytest.mark.parametrize("notebook", ["00_bericht", "03_stufe_a_teamkollegen", "06_interpretation"])
def test_thr_mod_heisst_unruhe_am_gas(notebook):
    """thr_mod ist die Streuung der Änderungen am Gaspedal (src/aufbereitung.py), kein Anteil Teilgas."""
    zellen = json.loads((PROJEKTORDNER / "notebooks" / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    quelle = "".join(_text(z) for z in zellen)
    namen = re.findall(r'"thr_mod": "([^"]+)"', quelle)
    assert namen and set(namen) == {"Unruhe am Gas"} and "Teilgas" not in quelle


def test_stufe_a_wird_als_mittel_der_duelle_beschrieben(zellen):
    """mean_acc ist ein Mittel über die Duelle, nicht der Anteil aller Runden."""
    stufe_a_wert = re.compile(r"(mean_acc|a_kurz)[^{}]*\}\s*der Runden")      # Platzhalter direkt vor „der Runden“
    zeilen = [zeile for z in zellen if z["cell_type"] == "code" for zeile in _text(z).split("\n") if stufe_a_wert.search(zeile)]
    assert zeilen and all("im Mittel der Duelle" in zeile for zeile in zeilen)


def test_leakage_sprung_vergleicht_dasselbe_modell(zellen):
    """Der Sprung zufällige Runden → LORO zeigt die Leakage nur, wenn beide Werte von der L2-Regression stammen."""
    zeilen = [zeile for z in zellen if z["cell_type"] == "code" for zeile in _text(z).split("\n")
              if "Der Sprung von" in zeile]
    assert zeilen and all("gemischt_b['accuracy']" in zeile and "l2_loro['accuracy']" in zeile for zeile in zeilen)
