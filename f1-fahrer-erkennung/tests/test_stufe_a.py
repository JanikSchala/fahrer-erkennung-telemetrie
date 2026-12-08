"""Tests für src/stufe_a.py: Duelle zwischen Teamkollegen."""
from sklearn.neighbors import KNeighborsClassifier

from src.aufbereitung import rennmittel_abziehen
from src.modelle import modelle_erzeugen
from src.stufe_a import stufe_a_rechnen, stufe_a_zusammenfassen, teamkollegen_paare
from tests.kuenstliche_daten import kuenstliche_runden


def _nur_l2():
    return {"logreg_l2": modelle_erzeugen()["logreg_l2"]}


def test_zahl_der_teamkollegen_paare():
    assert len(teamkollegen_paare(kuenstliche_runden())) == 12      # 2 Teams x 6 Rennen


def test_team_mit_nur_einem_fahrer_ergibt_kein_duell():
    runden = kuenstliche_runden()
    runden = runden[~((runden["driver"] == "BBB") & (runden["race_id"] == "2022-01"))]
    assert all(not (duell.rennen == "2022-01" and duell.team == "T1") for duell in teamkollegen_paare(runden))


def test_stufe_a_erkennt_das_fahrersignal():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    for modus in ("same_race_halves", "loro"):
        zusammenfassung = stufe_a_zusammenfassen(stufe_a_rechnen(runden, _nur_l2(), modus), modus)
        assert zusammenfassung.loc["logreg_l2", "mean_acc"] > 0.9, modus


def test_stufe_a_ohne_fahrersignal_liegt_beim_zufall():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=0.0))
    zusammenfassung = stufe_a_zusammenfassen(stufe_a_rechnen(runden, _nur_l2(), "loro"), "loro")
    assert 0.35 < zusammenfassung.loc["logreg_l2", "mean_acc"] < 0.65


def test_teamwechsel_in_der_saison_paart_je_rennen():
    runden = kuenstliche_runden(anzahl_rennen=6, wechsel={"AAA": ("T2", 3)})
    vorletztes_rennen = sorted(runden["race_id"].unique())[4]
    paare = [duell for duell in teamkollegen_paare(runden) if duell.rennen == vorletztes_rennen]
    assert {duell.team for duell in paare} == {"T2"}
    assert {frozenset((duell.fahrer_a, duell.fahrer_b)) for duell in paare} == {
        frozenset(("AAA", "CCC")), frozenset(("AAA", "DDD")), frozenset(("CCC", "DDD"))}


def test_loro_ueberspringt_und_zaehlt_paare_mit_zu_wenigen_rennen():
    runden = rennmittel_abziehen(kuenstliche_runden(anzahl_rennen=4, rennen_je_jahr=2, fahrersignal=2.0))
    tabelle = stufe_a_rechnen(runden, _nur_l2(), "loro")
    assert len(tabelle) == 8 and tabelle["accuracy"].isna().all()
    assert (tabelle["status"] != "ok").all()
    assert stufe_a_zusammenfassen(tabelle, "loro").empty


def test_nie_testen_rennen_werden_nicht_getestet_aber_trainiert():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    tabelle = stufe_a_rechnen(runden, _nur_l2(), "loro", nie_testen=["2022-01"])
    assert "2022-01" not in set(tabelle["race_id"])
    assert (tabelle["status"] == "ok").all() and len(tabelle) == 10


def test_parallel_gerechnet_ergibt_dieselbe_tabelle():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=1.0))
    nacheinander = stufe_a_rechnen(runden, _nur_l2(), "same_race_halves")
    parallel = stufe_a_rechnen(runden, _nur_l2(), "same_race_halves", prozesse=2)
    assert nacheinander.equals(parallel)


def test_nur_testen_beschraenkt_die_duelle():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    tabelle = stufe_a_rechnen(runden, _nur_l2(), "loro", nur_testen=["2022-01", "2023-02"])
    assert set(tabelle["race_id"]) == {"2022-01", "2023-02"}
    assert (tabelle["status"] == "ok").all()


def test_fehlerhaftes_modell_wird_vermerkt_statt_abzubrechen():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    modelle = {**_nur_l2(), "knn_big": KNeighborsClassifier(n_neighbors=50)}   # mehr Nachbarn als Trainingsrunden
    tabelle = stufe_a_rechnen(runden, modelle, "same_race_halves")
    fehlerhaft = tabelle[tabelle["model"] == "knn_big"]
    assert fehlerhaft["accuracy"].isna().all() and fehlerhaft["status"].str.startswith("Fehler").all()
    assert (tabelle.loc[tabelle["model"] == "logreg_l2", "status"] == "ok").all()
    assert "knn_big" not in stufe_a_zusammenfassen(tabelle, "same_race_halves").index


def test_ergebnistabelle_behaelt_die_spalten_der_csv():
    runden = rennmittel_abziehen(kuenstliche_runden(fahrersignal=2.0))
    tabelle = stufe_a_rechnen(runden, _nur_l2(), "same_race_halves")
    assert list(tabelle.columns) == ["race_id", "year", "team", "driver_a", "driver_b",
                                     "model", "accuracy", "auc", "n_test", "status"]


def test_duelle_brauchen_im_probelauf_ein_fuenftel_der_runden(monkeypatch):
    runden = kuenstliche_runden(runden_je_fahrer=2)            # 2 Runden je Rennen: unter 8, aber über 8 // 5
    monkeypatch.delenv("F1_PROBELAUF", raising=False)
    monkeypatch.delenv("CNN_RAUCHTEST", raising=False)
    assert teamkollegen_paare(runden) == []
    monkeypatch.setenv("F1_PROBELAUF", "1")
    assert len(teamkollegen_paare(runden)) == len(teamkollegen_paare(kuenstliche_runden()))
