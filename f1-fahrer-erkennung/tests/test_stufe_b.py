"""Tests für src/stufe_b.py: alle Fahrer, Team-Genauigkeit und Genauigkeit im Team."""
import numpy as np
import pytest

from src.aufbereitung import merkmalsmatrix, rennmittel_abziehen, teammittel_abziehen
from src.aufteilung import pruefe_keine_ueberschneidung
from src.modelle import modelle_erzeugen
from src.stufe_b import aufteilungen_stufe_b, ergebnistabelle, stufe_b_rechnen
from tests.kuenstliche_daten import kuenstliche_runden


def _nur_lda():
    return {"lda": modelle_erzeugen()["lda"]}


def test_stufe_b_erkennt_fahrersignal_und_teameffekt():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    ergebnis = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    assert ergebnis.genauigkeit > 0.9 and ergebnis.zufall == pytest.approx(0.25) and ergebnis.anzahl_fahrer == 4
    nur_team = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0))
    ergebnis_nur_team = stufe_b_rechnen(nur_team, _nur_lda(), "loro", mindestrunden=10)["lda"]
    assert ergebnis_nur_team.team_genauigkeit > 0.9 and ergebnis_nur_team.genauigkeit < 0.7   # erkennt Auto, nicht Fahrer


def test_kontrollmodell_bleibt_nahe_am_zufall():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    ergebnis = stufe_b_rechnen(runden, {"forest": modelle_erzeugen()["forest"]}, "loro", merkmalsart="nuisance",
                               mindestrunden=10)["forest"]
    assert ergebnis.genauigkeit < 0.4


def test_saisontest_misst_den_zufall_an_den_fahrern_im_test():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)          # 2022 bis 2025
    runden = runden[~((runden["driver"] == "DDD") & (runden["year"] == 2025))]
    ergebnis = stufe_b_rechnen(rennmittel_abziehen(runden), _nur_lda(), "season", mindestrunden=10)["lda"]
    assert ergebnis.anzahl_fahrer == 4 and ergebnis.zufall == pytest.approx(1 / 3)


def test_nie_testen_rennen_sind_in_keiner_aufteilung_im_test():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    ausgenommen = ["2022-01", "2025-02"]
    rennen = runden["race_id"].to_numpy()
    for aufteilung in ("loro", "group10", "season"):
        aufteilungen = list(aufteilungen_stufe_b(runden, aufteilung, nie_testen=ausgenommen))
        getestet = set().union(*[set(rennen[test]) for _, test in aufteilungen])
        assert not getestet & set(ausgenommen), aufteilung
        for training, test in aufteilungen:
            pruefe_keine_ueberschneidung(runden, training, test)
    je_rennen = list(aufteilungen_stufe_b(runden, "loro", nie_testen=ausgenommen))
    assert len(je_rennen) == 6 and all(np.isin(np.flatnonzero(rennen == "2022-01"), training).all() for training, _ in je_rennen)


def test_vorhersagen_und_ergebnistabelle():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    ergebnisse = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)
    vorhersagen = ergebnisse["lda"].vorhersagen
    assert {"race_id", "year", "team", "driver", "pred", "in_top3"} <= set(vorhersagen.columns)
    assert len(vorhersagen) == len(runden)
    assert vorhersagen["in_top3"].mean() >= (vorhersagen["pred"] == vorhersagen["driver"]).mean()
    assert ergebnisse["lda"].verwechslungen.shape == (4, 4)
    tabelle = ergebnistabelle(ergebnisse)
    assert list(tabelle["model"]) == ["lda"] and "confusion" not in tabelle.columns and "predictions" not in tabelle.columns


def test_ergebnistabelle_behaelt_die_spalten_der_csv():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    tabelle = ergebnistabelle(stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10))
    assert list(tabelle.columns) == ["model", "split", "use", "accuracy", "balanced_accuracy", "top3", "team_accuracy",
                                     "within_team_accuracy", "chance", "n_classes", "n_skipped"]


def test_merkmalsmatrix_mit_ausgewaehlten_kanaelen():
    runden = kuenstliche_runden()
    assert merkmalsmatrix(runden).shape[1] == 1605
    assert merkmalsmatrix(runden, kanaele=("speed",)).shape[1] == 400
    assert merkmalsmatrix(runden, kanaele=("speed", "gear")).shape[1] == 800


def test_team_genauigkeit_nimmt_bei_wechslern_das_team_dieses_rennens():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)},
                                                    fahrersignal=0.0, teamsignal=3.0))
    ergebnis = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    assert ergebnis.team_genauigkeit > 0.85


def test_parallel_gerechnet_ergibt_dasselbe():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0))
    nacheinander = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    parallel = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10, prozesse=2)["lda"]
    assert nacheinander.genauigkeit == parallel.genauigkeit and nacheinander.vorhersagen.equals(parallel.vorhersagen)


def test_ausgeglichene_genauigkeit_ist_das_mittel_je_fahrer():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.3))
    ergebnis = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    vorhersagen = ergebnis.vorhersagen
    erwartet = (vorhersagen["pred"] == vorhersagen["driver"]).groupby(vorhersagen["driver"]).mean().mean()
    assert ergebnis.ausgeglichene_genauigkeit == pytest.approx(erwartet)
    assert "balanced_accuracy" in ergebnistabelle({"lda": ergebnis}).columns


def test_teamrelative_merkmale_entfernen_das_auto_und_behalten_den_fahrer():
    nur_auto = teammittel_abziehen(rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0)))
    ergebnis = stufe_b_rechnen(nur_auto, _nur_lda(), "loro", mindestrunden=10)["lda"]
    assert ergebnis.genauigkeit < 0.4                                   # ohne Fahrersignal bleibt nur Raten
    mit_fahrer = teammittel_abziehen(rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0, teamsignal=3.0)))
    assert stufe_b_rechnen(mit_fahrer, _nur_lda(), "loro", mindestrunden=10)["lda"].genauigkeit > 0.9


def test_wahl_im_team_nimmt_nur_teamkollegen():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    ergebnis = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    vorhersagen = ergebnis.vorhersagen
    kollegen = runden.groupby(["race_id", "team"])["driver"].agg(set)
    assert all(gewaehlt in kollegen[(rennen, team)] for rennen, team, gewaehlt
               in zip(vorhersagen["race_id"], vorhersagen["team"], vorhersagen["pred_in_team"]))
    assert ergebnis.genauigkeit_im_team == pytest.approx((vorhersagen["pred_in_team"] == vorhersagen["driver"]).mean())
    assert ergebnis.genauigkeit_im_team > 0.9


def test_wahl_im_team_ist_ohne_fahrersignal_ein_muenzwurf():
    nur_team = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0, teamsignal=3.0))
    ergebnis = stufe_b_rechnen(nur_team, _nur_lda(), "loro", mindestrunden=10)["lda"]
    assert 0.3 < ergebnis.genauigkeit_im_team < 0.7 and ergebnis.team_genauigkeit > 0.9
    assert "within_team_accuracy" in ergebnistabelle({"lda": ergebnis}).columns


def test_wahl_im_team_zaehlt_nur_teams_mit_zwei_fahrern():
    # Review: mit nur einem Fahrer des Teams im Rennen ist pred_in_team trivial richtig und zählt nicht
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=4, fahrersignal=0.0, teamsignal=3.0))
    runden = runden[~((runden["driver"] == "BBB") & runden["race_id"].isin(["2022-01", "2022-02", "2023-01", "2023-02"]))]
    ergebnis = stufe_b_rechnen(runden, _nur_lda(), "loro", mindestrunden=10)["lda"]
    vorhersagen = ergebnis.vorhersagen
    zwei_fahrer = vorhersagen.groupby(["race_id", "team"])["driver"].transform("nunique") >= 2
    assert ergebnis.genauigkeit_im_team == pytest.approx(
        (vorhersagen.loc[zwei_fahrer, "pred_in_team"] == vorhersagen.loc[zwei_fahrer, "driver"]).mean())


TRAININGSGROESSEN = []


class _ZaehlendeLda(__import__("sklearn.discriminant_analysis", fromlist=["x"]).LinearDiscriminantAnalysis):
    """LDA, die sich merkt, mit wie vielen Runden sie trainiert wurde."""

    def fit(self, X, y):
        TRAININGSGROESSEN.append((len(X), set(y)))
        return super().fit(X, y)


def _zusatzrunden():
    """Künstliche ältere Saisons: andere Rennen (2018 bis 2019), dazu ein Fahrer, den es 2022 bis 2025 nicht gibt."""
    alt = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0, startwert=7))
    alt = alt.assign(year=alt["year"] - 4, race_id=(alt["year"] - 4).astype(str) + alt["race_id"].str[4:])
    alt.loc[alt.index[:30], "driver"] = "ZZZ"
    return alt


def test_zusatz_training_aendert_die_testrunden_nicht_und_vergroessert_das_training():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    zusatz = _zusatzrunden()
    TRAININGSGROESSEN.clear()
    ohne = stufe_b_rechnen(runden, {"lda": _ZaehlendeLda()}, "loro", mindestrunden=10)["lda"]
    groessen_ohne = list(TRAININGSGROESSEN)
    TRAININGSGROESSEN.clear()
    mit = stufe_b_rechnen(runden, {"lda": _ZaehlendeLda()}, "loro", mindestrunden=10, zusatz_training=zusatz)["lda"]
    zusatz_geeignet = int((zusatz["driver"] != "ZZZ").sum())
    assert [g for g, _ in TRAININGSGROESSEN] == [g + zusatz_geeignet for g, _ in groessen_ohne]
    assert all("ZZZ" not in fahrer for _, fahrer in TRAININGSGROESSEN)          # fremde Fahrer bleiben draußen
    spalten = ["race_id", "year", "team", "driver"]
    assert mit.vorhersagen[spalten].equals(ohne.vorhersagen[spalten])             # dieselben Testrunden
    assert not mit.vorhersagen["race_id"].str.startswith(("2018", "2019")).any()
    assert mit.anzahl_fahrer == ohne.anzahl_fahrer


def test_zusatz_training_im_saisontest():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=12, fahrersignal=2.0))
    ohne = stufe_b_rechnen(runden, {"lda": modelle_erzeugen()["lda"]}, "season", mindestrunden=10)["lda"]
    mit = stufe_b_rechnen(runden, {"lda": modelle_erzeugen()["lda"]}, "season", mindestrunden=10,
                          zusatz_training=_zusatzrunden())["lda"]
    assert len(mit.vorhersagen) == len(ohne.vorhersagen) > 0
    assert set(mit.vorhersagen["year"]) == {2025}
