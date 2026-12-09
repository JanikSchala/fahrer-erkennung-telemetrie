"""Schutz beim Umbenennen der Skripte: Jedes Skript schreibt seine Ergebnisse weiter unter denselben
Dateinamen (sonst rechnet der Server teure Läufe neu), und die Herkunftstabelle nennt nur Skripte, die es gibt."""
from pathlib import Path

import pytest

from src.ergebnisse import HERKUNFT
from src.konstanten import PROJEKTORDNER

SKRIPTORDNER = PROJEKTORDNER / "scripts"

# Je Skript die Teile von Dateinamen und Abschnittsnamen, die schon vor dem Umbenennen so im Skript standen
DATEINAMEN_JE_SKRIPT = {
    "rechne_tuning.py": ['"tuning_nuisance_"', '"tuning_teamrel_"', '"tuning_"', '"_ext"'],
    "rechne_tuning_stufe_a.py": ['f"tuning_stage_a_{', '"_ext"', '"same_race_halves"', '"loro"'],
    "rechne_stufe_a.py": ['f"stage_a_{', 'f"tuning_stage_a_{', '"same_race_halves"', '"loro"', '_cnn.csv"'],
    "rechne_stufe_b.py": ['f"stage_b_{', 'f"stage_b_pred_{', '"stage_b_shuffle_logreg_l2.csv"', '"tuning_nuisance_"',
                          '"tuning_teamrel_"', '"loro_balanced"', '"loro_nuisance"', '"season_nuisance"',
                          'f"channels_{', 'f"grid_{', '"align"', '"fuel_trend_lda"', '"fuel_none"', '"loro_teamrel"',
                          '"season_teamrel"', '"speed_throttle_brake"', '"all_channels"', '"main"', '"balanced"',
                          '"nuisance"', '"season"', '"shuffle"', '"channels"', '"grid"', '"fuel"', '"teamrel"',
                          '"--mit-cnn"'],
    "rechne_stufe_c.py": ['f"stage_c_{', 'f"stage_c_samerace_{'],
    "rechne_interpretation.py": ['"importance_forest.csv"', '"lasso_coef.csv"', '"lasso_coef_by_driver.csv"',
                                 '"learning_curve.csv"', '"lda_projection.csv"', '"importance"', '"lasso"',
                                 '"curve"', '"projection"'],
    "rechne_tuning_cnn.py": ['"tuning_cnn.csv"'],
    "rechne_cnn_pruefungen.py": ['"cnn_pruefungen.csv"', '"cnn_saliency.csv"'],
    "erweiterung_verkehr.py": ['"explore_traffic.csv"', '"traffic"'],
    "erweiterung_daten.py": ['f"explore_ext_{', '"era_b"', '"era_c"', '"cross"', '"quali"', '"more_b"',
                             'f"explore_ext_more_b_{', 'f"explore_ext_more_b_pred_{', '"--modelle"',
                             '"features_2018_2021"', '"features_quali"'],
}


@pytest.mark.parametrize("skript", sorted(DATEINAMEN_JE_SKRIPT))
def test_skripte_schreiben_dieselben_dateinamen(skript):
    quelltext = (SKRIPTORDNER / skript).read_text(encoding="utf-8")
    fehlend = [teil for teil in DATEINAMEN_JE_SKRIPT[skript] if teil not in quelltext]
    assert not fehlend, (skript, fehlend)


def test_herkunft_nennt_nur_vorhandene_skripte():
    skripte = [quelle for quelle in HERKUNFT.values() if quelle.startswith("scripts.")]
    assert skripte
    fehlend = [skript for skript in skripte if not (PROJEKTORDNER / (skript.replace(".", "/") + ".py")).exists()]
    assert not fehlend, fehlend


def test_stufe_b_speichern_schreibt_dieselben_dateien_und_spalten(tmp_path, monkeypatch):
    # Review: der Teil-String-Test oben fände einen falsch zusammengesetzten Dateinamen nicht. Hier wird
    # wirklich gespeichert und mit der echten CSV aus results/ verglichen.
    import pandas as pd

    import scripts.rechne_stufe_b as rechne_stufe_b
    from src.aufbereitung import rennmittel_abziehen
    from src.modelle import modelle_erzeugen
    from tests.kuenstliche_daten import kuenstliche_runden

    monkeypatch.setattr(rechne_stufe_b, "ERGEBNISORDNER", tmp_path)
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    modelle = {"lda": modelle_erzeugen()["lda"]}
    rechne_stufe_b.stufe_b_speichern("loro", runden, modelle, "loro", nie_testen=[], prozesse=1,
                                      vorhersagen_speichern=True, mindestrunden=10)
    assert sorted(datei.name for datei in tmp_path.iterdir()) == ["stage_b_loro_lda.csv", "stage_b_pred_loro_lda.csv"]
    for datei in ("stage_b_loro_lda.csv", "stage_b_pred_loro_lda.csv"):
        echte_datei = PROJEKTORDNER / "results" / datei
        if echte_datei.exists():
            assert list(pd.read_csv(tmp_path / datei, nrows=0).columns) == list(pd.read_csv(echte_datei, nrows=0).columns), datei


# --- Rechenlogik als Funktionen (Bericht-Notebook): schreiben, Fertiges überspringen, Prozesse begrenzen ---

import importlib  # noqa: E402

import pandas as pd  # noqa: E402

from tests.kuenstliche_daten import kuenstliche_runden  # noqa: E402

TUNING_RENNEN = ["2022-01", "2023-01"]


def _skript(name, monkeypatch, tmp_path, runden=None):
    """Skriptmodul mit tmp_path als Ergebnisordner und künstlichen Daten statt der echten Merkmale."""
    modul = importlib.import_module(f"scripts.{name}")
    runden = kuenstliche_runden(fahrersignal=2.0) if runden is None else runden
    monkeypatch.setattr(modul, "ERGEBNISORDNER", tmp_path)
    for funktion, ersatz in (("merkmale_laden", lambda *a, **k: runden.copy()), ("aufbereiten", lambda r, **k: r),
                             ("geeignete_fahrer", lambda r, *a, **k: sorted(r["driver"].unique())),
                             ("tuning_rennen_waehlen", lambda *a, **k: TUNING_RENNEN)):
        if hasattr(modul, funktion):
            monkeypatch.setattr(modul, funktion, ersatz)
    return modul


class _Zaehler:
    """Ersatz für eine teure Rechnung: merkt sich die Aufrufe und gibt eine kleine Tabelle zurück."""

    def __init__(self, rueckgabe):
        self.rueckgabe, self.aufrufe = rueckgabe, []

    def __call__(self, *argumente, **schluessel):
        self.aufrufe.append((argumente, schluessel))
        return self.rueckgabe() if callable(self.rueckgabe) else self.rueckgabe


def _dateien(ordner):
    return sorted(datei.name for datei in ordner.iterdir() if datei.is_file())


def test_tuning_klassisch_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_tuning", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"accuracy": [0.5], "top3": [0.7], "seconds": [1.0]}))
    monkeypatch.setattr(modul, "einstellungen_bewerten", zaehler)
    monkeypatch.setattr(modul, "teamrelative_merkmale", lambda runden, fahrer: runden)
    modul.tuning_klassisch(["lda", "knn"], prozesse=1)
    modul.tuning_klassisch(["lda"], art="teamrelativ", prozesse=1)
    modul.tuning_klassisch(["lda"], nachtrag=True, prozesse=1)
    modul.tuning_klassisch(art="kontrollmodell", prozesse=1)
    from src.einstellungen_waehlen import GITTER_KONTROLLMODELL
    erwartet = sorted(["tuning_lda.csv", "tuning_knn.csv", "tuning_teamrel_lda.csv", "tuning_lda_ext.csv"]
                      + [f"tuning_nuisance_{name}.csv" for name in GITTER_KONTROLLMODELL])
    assert _dateien(tmp_path) == erwartet
    aufrufe = len(zaehler.aufrufe)
    modul.tuning_klassisch(["lda", "knn"], prozesse=1)
    assert len(zaehler.aufrufe) == aufrufe


def test_tuning_stufe_a_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_tuning_stufe_a", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"mean_acc": [0.5], "mean_auc": [0.6], "n_duels": [4], "seconds": [1.0]}))
    monkeypatch.setattr(modul, "einstellungen_bewerten_stufe_a", zaehler)
    modul.tuning_stufe_a("loro", ["lda", "knn"], prozesse=1)
    assert _dateien(tmp_path) == ["tuning_stage_a_loro_knn.csv", "tuning_stage_a_loro_lda.csv"]
    modul.tuning_stufe_a("loro", ["lda", "knn"], prozesse=1)
    assert len(zaehler.aufrufe) == 2


def test_stufe_a_laufen_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_stufe_a", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"model": ["lda"], "acc": [0.6]}))
    monkeypatch.setattr(modul, "stufe_a_rechnen", zaehler)
    monkeypatch.setattr(modul, "stufe_a_zusammenfassen", lambda tabelle, modus: tabelle)
    monkeypatch.setattr(modul, "modelle_mit_besten_einstellungen", lambda *a, **k: {"lda": None})
    monkeypatch.setattr(modul, "cnn_mit_besten_einstellungen", lambda *a, **k: None)
    with pytest.raises(FileNotFoundError, match="rechne_tuning_stufe_a"):     # ohne Tuning kein stiller Rückfall
        modul.stufe_a_laufen(prozesse=1)
    from src.einstellungen_waehlen import GITTER_STUFE_A
    for modus in ("same_race_halves", "loro"):
        for name in GITTER_STUFE_A:
            (tmp_path / f"tuning_stage_a_{modus}_{name}.csv").write_text("mean_acc\n0.5\n")
    modul.stufe_a_laufen(prozesse=1)
    modul.stufe_a_laufen(prozesse=1, mit_cnn=True)
    neu = set(_dateien(tmp_path)) - {f"tuning_stage_a_{m}_{n}.csv" for m in ("same_race_halves", "loro")
                                     for n in GITTER_STUFE_A}
    assert neu == {"stage_a_same_race_halves.csv", "stage_a_loro.csv", "stage_a_same_race_halves_cnn.csv",
                   "stage_a_loro_cnn.csv"}
    modul.stufe_a_laufen(prozesse=1)
    modul.stufe_a_laufen(prozesse=1, mit_cnn=True)
    assert len(zaehler.aufrufe) == 4


def test_stufe_b_abschnitt_rechnet_die_kennungen_des_abschnitts(tmp_path, monkeypatch):
    modul = _skript("rechne_stufe_b", monkeypatch, tmp_path)
    gespeichert = []
    monkeypatch.setattr(modul, "stufe_b_speichern", lambda kennung, runden, modelle, *a, **k:
                        gespeichert.append((kennung, tuple(modelle))))
    monkeypatch.setattr(modul, "modelle_mit_besten_einstellungen", lambda praefix, *a, **k: {
        name: None for name in ("lda", "logreg_l2", "forest", "knn")})
    monkeypatch.setattr(modul, "cnn_mit_besten_einstellungen", lambda *a, **k: None)
    with pytest.raises(FileNotFoundError, match="teamrelativ"):
        modul.stufe_b_abschnitt("teamrel", prozesse=1)
    for name in ("lda", "logreg_l2", "forest"):
        (tmp_path / f"tuning_teamrel_{name}.csv").write_text("accuracy\n0.5\n")
    modul.stufe_b_abschnitt("teamrel", prozesse=1)
    modul.stufe_b_abschnitt("season", prozesse=1, mit_cnn=True)
    assert gespeichert == [("loro_teamrel", ("lda", "logreg_l2", "forest")),
                           ("season_teamrel", ("lda", "logreg_l2", "forest")), ("season", ("cnn",))]
    with pytest.raises(ValueError):
        modul.stufe_b_abschnitt("channels", prozesse=1, mit_cnn=True)
    with pytest.raises(ValueError):
        modul.stufe_b_abschnitt("gibt_es_nicht", prozesse=1)


def test_stufe_b_shuffle_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_stufe_b", monkeypatch, tmp_path)
    from types import SimpleNamespace
    zaehler = _Zaehler(SimpleNamespace(genauigkeit=0.9, top3=0.95))
    monkeypatch.setattr(modul, "ueber_aufteilungen_bewerten", zaehler)
    monkeypatch.setattr(modul, "modelle_mit_besten_einstellungen", lambda *a, **k: {})
    modul.stufe_b_abschnitt("shuffle", prozesse=1)
    modul.stufe_b_abschnitt("shuffle", prozesse=1)
    assert _dateien(tmp_path) == ["stage_b_shuffle_logreg_l2.csv"] and len(zaehler.aufrufe) == 1


def test_stufe_c_laufen_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_stufe_c", monkeypatch, tmp_path)
    zaehler = _Zaehler(lambda: pd.DataFrame({"share_as_driver": [0.2], "share_as_new_team_driver": [0.5]}))
    monkeypatch.setattr(modul, "stufe_c_rechnen", zaehler)
    monkeypatch.setattr(modul, "cnn_mit_besten_einstellungen", lambda *a, **k: None)
    modul.stufe_c_laufen(["lda", "cnn"], prozesse=1)
    modul.stufe_c_laufen(["lda"], prozesse=1, rennen_gruppen=0)
    assert _dateien(tmp_path) == ["stage_c_cnn.csv", "stage_c_lda.csv", "stage_c_samerace_lda.csv"]
    modul.stufe_c_laufen(["lda", "cnn"], prozesse=1)
    assert len(zaehler.aufrufe) == 3


def test_interpretation_abschnitt_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    import numpy as np
    modul = _skript("rechne_interpretation", monkeypatch, tmp_path)
    zaehler = _Zaehler(lambda: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(modul, "wichtigkeit_rechnen", zaehler)
    monkeypatch.setattr(modul, "teamrelative_merkmale", lambda runden, fahrer: runden)
    monkeypatch.setattr(modul, "lasso_rechnen", lambda runden: (zaehler(), zaehler()))
    monkeypatch.setattr(modul, "lernkurve_ueber_saisons", lambda *a, **k: zaehler())
    monkeypatch.setattr(modul, "lda_projektion", lambda merkmale, fahrer: (
        zaehler.aufrufe.append(1) or np.zeros((len(merkmale), 2)), (0.5, 0.2)))
    for abschnitt in modul.ABSCHNITTE:
        modul.interpretation_abschnitt(abschnitt, prozesse=1)
    assert _dateien(tmp_path) == ["importance_forest.csv", "lasso_coef.csv", "lasso_coef_by_driver.csv",
                                  "lda_projection.csv", "learning_curve.csv"]
    aufrufe = len(zaehler.aufrufe)
    for abschnitt in modul.ABSCHNITTE:
        modul.interpretation_abschnitt(abschnitt, prozesse=1)
    assert len(zaehler.aufrufe) == aufrufe
    with pytest.raises(ValueError):
        modul.interpretation_abschnitt("gibt_es_nicht", prozesse=1)


def test_tuning_cnn_laufen_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_tuning_cnn", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"breite": [1], "epochen": [30], "verschiebung": [3], "accuracy": [0.8]}))
    monkeypatch.setattr(modul, "tuning_rechnen", zaehler)
    modul.tuning_cnn_laufen(prozesse=1)
    modul.tuning_cnn_laufen(prozesse=1)
    assert _dateien(tmp_path) == ["tuning_cnn.csv"] and len(zaehler.aufrufe) == 1


def test_cnn_pruefungen_laufen_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_cnn_pruefungen", monkeypatch, tmp_path)
    zaehler = _Zaehler(lambda: (pd.DataFrame({"check": ["loro"], "accuracy": [0.8]}), pd.DataFrame({"point": [0]})))
    monkeypatch.setattr(modul, "pruefungen_rechnen", zaehler)
    modul.cnn_pruefungen_laufen(prozesse=1)
    modul.cnn_pruefungen_laufen(prozesse=1)
    assert _dateien(tmp_path) == ["cnn_pruefungen.csv", "cnn_saliency.csv"] and len(zaehler.aufrufe) == 1


def test_verkehr_laufen_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    # Review Focus 4: früher überschrieb das Skript die Datei bei jedem Lauf
    modul = _skript("erweiterung_verkehr", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"training": ["alle"], "model": ["lda"]}))
    monkeypatch.setattr(modul, "abstaende_laden", lambda: pd.DataFrame(columns=["race_id", "driver", "lap_number"]))
    monkeypatch.setattr(modul, "verkehr_rechnen", zaehler)
    modul.verkehr_laufen(prozesse=1)
    modul.verkehr_laufen(prozesse=1)
    assert _dateien(tmp_path) == ["explore_traffic.csv"] and len(zaehler.aufrufe) == 1


def test_erweiterung_teil_schreibt_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("erweiterung_daten", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"x": [1]}))
    monkeypatch.setitem(modul.TEILE, "era_b", zaehler)
    mehr = _Zaehler(None)
    monkeypatch.setattr(modul, "mehr_training", mehr)
    modul.erweiterung_teil("era_b", prozesse=1)
    modul.erweiterung_teil("era_b", prozesse=1)
    modul.erweiterung_teil("more_b", prozesse=1, modellnamen=["lda"])
    assert _dateien(tmp_path) == ["explore_ext_era_b.csv"] and len(zaehler.aufrufe) == 1
    assert mehr.aufrufe == [((1, ["lda"]), {})]
    with pytest.raises(ValueError):
        modul.erweiterung_teil("gibt_es_nicht", prozesse=1)


def test_funktionen_begrenzen_prozesse(tmp_path, monkeypatch):
    klassisch = _skript("rechne_tuning", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"accuracy": [0.5]}))
    monkeypatch.setattr(klassisch, "einstellungen_bewerten", zaehler)
    klassisch.tuning_klassisch(["lda"], prozesse=50)
    assert zaehler.aufrufe[0][1]["prozesse"] == 9
    cnn = _skript("rechne_tuning_cnn", monkeypatch, tmp_path)
    zaehler = _Zaehler(pd.DataFrame({"accuracy": [0.5]}))
    monkeypatch.setattr(cnn, "tuning_rechnen", zaehler)
    cnn.tuning_cnn_laufen(prozesse=50)
    assert zaehler.aufrufe[0][0][2] == 3


@pytest.mark.parametrize("skript, argumente, funktion, erwartet", [
    ("rechne_tuning", ["lda", "--prozesse", "4", "--teamrelativ"], "tuning_klassisch",
     [((["lda"],), {"art": "teamrelativ", "nachtrag": False, "prozesse": 4, "neu_rechnen": False})]),
    ("rechne_tuning", ["--kontrollmodell", "--nachtrag"], "tuning_klassisch",
     [((None,), {"art": "kontrollmodell", "nachtrag": True, "prozesse": 4, "neu_rechnen": False})]),
    ("rechne_tuning_stufe_a", ["loro", "knn", "--prozesse", "2"], "tuning_stufe_a",
     [(("loro", ["knn"]), {"nachtrag": False, "prozesse": 2, "neu_rechnen": False})]),
    ("rechne_stufe_a", ["--mit-cnn"], "stufe_a_laufen", [((), {"prozesse": 8, "mit_cnn": True, "neu_rechnen": False})]),
    ("rechne_stufe_b", ["main", "season", "--prozesse", "4"], "stufe_b_abschnitt",
     [(("main",), {"prozesse": 4, "mit_cnn": False}), (("season",), {"prozesse": 4, "mit_cnn": False})]),
    ("rechne_stufe_c", ["cnn", "--rennen-gruppen", "0"], "stufe_c_laufen",
     [((["cnn"],), {"prozesse": 12, "rennen_gruppen": 0})]),
    ("rechne_interpretation", ["lasso"], "interpretation_abschnitt", [(("lasso",), {"prozesse": 16})]),
    ("rechne_tuning_cnn", ["--neu-rechnen"], "tuning_cnn_laufen", [((), {"prozesse": 3, "neu_rechnen": True})]),
    ("rechne_cnn_pruefungen", [], "cnn_pruefungen_laufen", [((), {"prozesse": 3})]),
    ("erweiterung_verkehr", ["--prozesse", "5"], "verkehr_laufen", [((), {"prozesse": 5})]),
    ("erweiterung_daten", ["more_b", "--modelle", "cnn"], "erweiterung_teil",
     [(("more_b",), {"prozesse": 9, "modellnamen": ["cnn"]})]),
])
def test_main_reicht_argumente_weiter(monkeypatch, skript, argumente, funktion, erwartet):
    import sys
    modul = importlib.import_module(f"scripts.{skript}")
    aufrufe = []
    monkeypatch.setattr(modul, funktion, lambda *a, **k: aufrufe.append((a, k)))
    monkeypatch.setattr(sys, "argv", [skript, *argumente])
    modul.main()
    assert aufrufe == erwartet


def test_saison_zu_saison_nutzt_im_probelauf_die_kleinere_rundenschwelle(monkeypatch):
    import numpy as np
    from scripts.erweiterung_daten import fahrer_mit_genug_runden
    fahrer = np.array(["AAA"] * 30 + ["BBB"] * 10 + ["CCC"] * 120)
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    assert list(fahrer_mit_genug_runden(fahrer)) == ["CCC"]
    monkeypatch.setenv("F1_PROBELAUF", "1")
    assert set(fahrer_mit_genug_runden(fahrer)) == {"AAA", "CCC"}


def test_lstm_laufen_schreibt_tuning_und_stufe_b_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    """Das LSTM-Skript tunt auf den Tuning-Rennen, rechnet dann Stufe B (LORO, Saisontest) mit der besten Einstellung."""
    modul = _skript("rechne_lstm", monkeypatch, tmp_path)
    tuning = _Zaehler(pd.DataFrame({"versteckt": [32, 64], "epochen": [30, 30], "verschiebung": [10, 10],
                                    "accuracy": [0.6, 0.8]}))
    stufe_b = _Zaehler(None)
    monkeypatch.setattr(modul, "tuning_rechnen", tuning)
    monkeypatch.setattr(modul, "stufe_b_speichern", stufe_b)
    modul.lstm_laufen(prozesse=1)
    modul.lstm_laufen(prozesse=1)
    assert _dateien(tmp_path) == ["tuning_lstm.csv"] and len(tuning.aufrufe) == 1
    kennungen = [aufruf[0][0] for aufruf in stufe_b.aufrufe[:2]]
    assert kennungen == ["loro", "season"]
    assert stufe_b.aufrufe[0][0][2]["lstm"].versteckt == 64          # die beste Einstellung aus dem Tuning
    assert stufe_b.aufrufe[0][0][5] == 1                               # Prozesse: wie verlangt


def test_lstm_prozesse_sind_auf_drei_gpu_prozesse_begrenzt(tmp_path, monkeypatch):
    modul = _skript("rechne_lstm", monkeypatch, tmp_path)
    monkeypatch.setattr(modul, "tuning_rechnen", _Zaehler(pd.DataFrame({"versteckt": [32], "epochen": [30],
                                                                         "verschiebung": [10], "accuracy": [0.6]})))
    stufe_b = _Zaehler(None)
    monkeypatch.setattr(modul, "stufe_b_speichern", stufe_b)
    modul.lstm_laufen(prozesse=9)
    assert [aufruf[0][5] for aufruf in stufe_b.aufrufe] == [3, 3]


def test_minirocket_laufen_schreibt_tuning_und_stufe_b_und_ueberspringt_fertiges(tmp_path, monkeypatch):
    modul = _skript("rechne_minirocket", monkeypatch, tmp_path)
    tuning = _Zaehler(pd.DataFrame({"alpha": [10.0, 1000.0], "accuracy": [0.5, 0.7]}))
    stufe_b = _Zaehler(None)
    monkeypatch.setattr(modul, "tuning_rechnen", tuning)
    monkeypatch.setattr(modul, "stufe_b_speichern", stufe_b)
    modul.minirocket_laufen(prozesse=9)
    modul.minirocket_laufen(prozesse=9)
    assert _dateien(tmp_path) == ["tuning_minirocket.csv"] and len(tuning.aufrufe) == 1
    assert [aufruf[0][0] for aufruf in stufe_b.aufrufe[:2]] == ["loro", "season"]
    assert stufe_b.aufrufe[0][0][2]["minirocket"].alpha == 1000.0          # die beste Einstellung aus dem Tuning
    assert stufe_b.aufrufe[0][0][5] == 6                                   # höchstens 6 Prozesse
