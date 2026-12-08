"""Tests für src/einstellungen_waehlen.py: Tuning-Rennen, Gitter und das Lesen der besten Einstellung."""
import pandas as pd
import pytest

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen
from src.aufteilung import pruefe_keine_ueberschneidung
from src.einstellungen_waehlen import (GITTER, GITTER_KONTROLLMODELL, GITTER_NACHTRAG, GITTER_STUFE_A,
                                       GITTER_STUFE_A_NACHTRAG, aufteilungen_bewertung, aufteilungen_tuning,
                                       beste_einstellung, einstellungen_bewerten, einstellungen_bewerten_stufe_a,
                                       gitter_stufe_a, modelle_mit_besten_einstellungen, tuning_rennen_waehlen)
from src.konstanten import ERGEBNISORDNER
from src.modelle import modelle_erzeugen
from tests.kuenstliche_daten import kuenstliche_runden


def _als_liste(gitter):
    return gitter if isinstance(gitter, list) else [gitter]


def test_tuning_rennen_sind_je_jahr_verteilt_und_wiederholbar():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4)
    gewaehlt = tuning_rennen_waehlen(runden, je_jahr=2, zufallsstartwert=1)
    assert gewaehlt == tuning_rennen_waehlen(runden, je_jahr=2, zufallsstartwert=1)
    assert len(gewaehlt) == 4 and len(set(gewaehlt)) == 4
    assert sorted(int(rennen[:4]) for rennen in gewaehlt) == [2022, 2022, 2023, 2023]


def test_tuning_rennen_nimmt_alle_wenn_ein_jahr_weniger_hat():
    runden = kuenstliche_runden(anzahl_rennen=4, rennen_je_jahr=2)
    assert len(tuning_rennen_waehlen(runden, je_jahr=5)) == 4


def test_tuning_und_bewertung_testen_nie_dasselbe_rennen():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4)
    tuning_rennen = tuning_rennen_waehlen(runden, je_jahr=1)
    rennen = runden["race_id"].to_numpy()
    getestet_im_tuning = set().union(*[set(rennen[test]) for _, test in aufteilungen_tuning(runden, tuning_rennen)])
    getestet_in_bewertung = set().union(*[set(rennen[test]) for _, test in aufteilungen_bewertung(runden, tuning_rennen)])
    assert getestet_im_tuning == set(tuning_rennen)
    assert not getestet_im_tuning & getestet_in_bewertung
    assert getestet_im_tuning | getestet_in_bewertung == set(rennen)
    for training, test in list(aufteilungen_tuning(runden, tuning_rennen)) + list(aufteilungen_bewertung(runden, tuning_rennen)):
        pruefe_keine_ueberschneidung(runden, training, test)


def test_gitter_nennen_nur_vorhandene_einstellungen():
    modelle = modelle_erzeugen()
    assert set(GITTER) == set(modelle) and set(GITTER_NACHTRAG) <= set(modelle)
    for name, gitter in list(GITTER.items()) + list(GITTER_NACHTRAG.items()):
        gueltig = modelle[name].get_params()
        for teilgitter in _als_liste(gitter):
            assert teilgitter and all(schluessel in gueltig for schluessel in teilgitter), (
                name, [schluessel for schluessel in teilgitter if schluessel not in gueltig])


def test_einstellungen_bewerten_gibt_die_beste_zuerst():
    runden = kuenstliche_runden(fahrersignal=2.0)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    tuning_rennen = tuning_rennen_waehlen(runden, je_jahr=1)
    tabelle = einstellungen_bewerten("knn", merkmale, fahrer, runden, tuning_rennen,
                                     gitter={"kneighborsclassifier__n_neighbors": [3, 15]})
    assert len(tabelle) == 2
    assert tabelle["accuracy"].is_monotonic_decreasing
    assert {"kneighborsclassifier__n_neighbors", "accuracy", "top3", "seconds"} <= set(tabelle.columns)
    assert tabelle["accuracy"].iloc[0] > 0.9


def test_beste_einstellung_verbindet_gitter_und_nachtrag_und_laesst_k1_weg(tmp_path):
    pd.DataFrame({"kneighborsclassifier__n_neighbors": [15, 5], "accuracy": [0.30, 0.38],
                  "top3": [0.6, 0.59], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_knn.csv", index=False)
    pd.DataFrame({"kneighborsclassifier__n_neighbors": [1], "accuracy": [0.39],
                  "top3": [0.43], "seconds": [1]}).to_csv(tmp_path / "tuning_knn_ext.csv", index=False)
    assert beste_einstellung("knn", tmp_path) == {"kneighborsclassifier__n_neighbors": 5}
    pd.DataFrame({"max_features": ["sqrt", "0.05"], "min_samples_leaf": [1, 3], "accuracy": [0.4, 0.5],
                  "top3": [0, 0], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_forest.csv", index=False)
    assert beste_einstellung("forest", tmp_path) == {"max_features": 0.05, "min_samples_leaf": 3}


def test_modelle_nutzen_die_besten_einstellungen_aus_dem_tuning():
    modelle = modelle_erzeugen()
    for name in GITTER:
        if not (ERGEBNISORDNER / f"tuning_{name}.csv").exists():
            pytest.skip("keine Tuning-Ergebnisse")
        einstellungen = modelle[name].get_params()
        for schluessel, wert in beste_einstellung(name).items():
            assert einstellungen[schluessel] == wert, (name, schluessel, einstellungen[schluessel], wert)


def test_tuning_stufe_a_bewertet_nur_tuning_rennen():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    tabelle = einstellungen_bewerten_stufe_a("knn", runden, ["2022-01", "2023-01"], "same_race_halves",
                                             gitter={"kneighborsclassifier__n_neighbors": [3, 5]})
    assert len(tabelle) == 2 and tabelle["mean_acc"].is_monotonic_decreasing
    assert {"kneighborsclassifier__n_neighbors", "mean_acc", "mean_auc", "n_duels", "seconds"} <= set(tabelle.columns)
    assert (tabelle["n_duels"] == 4).all()                     # 2 Rennen x 2 Teams
    modelle = modelle_erzeugen()
    for name, gitter in GITTER_STUFE_A.items():
        for teilgitter in _als_liste(gitter):
            assert all(schluessel in modelle[name].get_params() for schluessel in teilgitter), name


def test_modelle_mit_besten_einstellungen_lesen_den_praefix(tmp_path):
    pd.DataFrame({"max_depth": [4, 8], "min_samples_leaf": [3, 1], "mean_acc": [0.7, 0.6], "mean_auc": [0, 0],
                  "n_duels": [1, 1], "seconds": [1, 1]}).to_csv(tmp_path / "tuning_stage_a_loro_tree.csv", index=False)
    assert beste_einstellung("tree", tmp_path, praefix="tuning_stage_a_loro_", kennzahl="mean_acc") == {
        "max_depth": 4, "min_samples_leaf": 3}
    modelle = modelle_mit_besten_einstellungen("tuning_stage_a_loro_", tmp_path, kennzahl="mean_acc")
    assert modelle["tree"].get_params()["max_depth"] == 4

    def verschachtelte_einstellungen(modell):
        return {schluessel: wert for schluessel, wert in modell.get_params().items() if "__" in schluessel}
    assert verschachtelte_einstellungen(modelle["lda"]) == verschachtelte_einstellungen(modelle_erzeugen()["lda"])  # ohne Datei: Standard


def test_gitter_stufe_a_haelt_knn_in_der_rennhaelfte_klein():
    nachbarn = gitter_stufe_a("knn", "same_race_halves")["kneighborsclassifier__n_neighbors"]
    assert max(nachbarn) <= 7                                  # 8 Trainingsrunden sind das Minimum
    assert gitter_stufe_a("lda", "loro") == gitter_stufe_a("lda", "same_race_halves")


def test_nachtrag_stufe_a_nennt_nur_vorhandene_einstellungen():
    modelle = modelle_erzeugen()
    for modus, gitter_je_modell in GITTER_STUFE_A_NACHTRAG.items():
        for name, gitter in gitter_je_modell.items():
            for teilgitter in _als_liste(gitter):
                assert all(schluessel in modelle[name].get_params() for schluessel in teilgitter), (modus, name)


def test_gitter_kontrollmodell_nennt_nur_vorhandene_einstellungen():
    modelle = modelle_erzeugen()
    assert set(GITTER_KONTROLLMODELL) == {"forest", "logreg_l2"}
    for name, gitter in GITTER_KONTROLLMODELL.items():
        assert all(schluessel in modelle[name].get_params() for schluessel in gitter), name


def test_tuning_nimmt_im_probelauf_nur_die_erste_einstellung(monkeypatch):
    runden = kuenstliche_runden(fahrersignal=2.0)
    merkmale, fahrer = merkmalsmatrix(runden), runden["driver"].to_numpy()
    tuning_rennen = tuning_rennen_waehlen(runden, je_jahr=1)
    gitter = {"kneighborsclassifier__n_neighbors": [3, 5, 15]}
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    assert len(einstellungen_bewerten("knn", merkmale, fahrer, runden, tuning_rennen, gitter=gitter)) == 3
    monkeypatch.setenv("F1_PROBELAUF", "1")
    assert len(einstellungen_bewerten("knn", merkmale, fahrer, runden, tuning_rennen, gitter=gitter)) == 1
    stufe_a = einstellungen_bewerten_stufe_a("knn", rennmittel_abziehen(runden), tuning_rennen, "same_race_halves",
                                             gitter=gitter)
    assert len(stufe_a) == 1
