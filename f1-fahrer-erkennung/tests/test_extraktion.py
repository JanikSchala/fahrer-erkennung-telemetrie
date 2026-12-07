import fastf1
import numpy as np
import pandas as pd
import pytest
from fastf1.exceptions import RateLimitExceededError

import src.extraktion as extraktion
from src.extraktion import abstand_zum_vordermann, alle_rennen_extrahieren, sitzung_extrahieren
from src.konstanten import BESCHREIBENDE_SPALTEN, merkmalsspalten

PROTOKOLL_SPALTEN = ["year", "round", "event", "status", "rows", "message"]


def _kuenstliche_tabelle(jahr, rennnummer):
    spalten = list(BESCHREIBENDE_SPALTEN) + merkmalsspalten()
    return pd.DataFrame(np.zeros((3, len(spalten))), columns=spalten)


def test_vorhandene_dateien_werden_uebersprungen(tmp_path):
    (tmp_path / "2024_01.parquet").write_bytes(b"x")
    aufrufe = []
    protokoll = alle_rennen_extrahieren([2024], tmp_path, tmp_path / "c",
                                        rennen_funktion=lambda jahr: [(1, "Bahrain")],
                                        extraktions_funktion=lambda jahr, rennnummer: aufrufe.append(rennnummer))
    assert protokoll["status"].tolist() == ["skipped_exists"] and aufrufe == []


def test_ein_fehler_in_einem_rennen_stoppt_den_lauf_nicht(tmp_path):
    def scheitert_bei_rennen_2(jahr, rennnummer):
        if rennnummer == 2:
            raise RuntimeError("DataNotLoadedError")
        return _kuenstliche_tabelle(jahr, rennnummer)
    protokoll = alle_rennen_extrahieren([2024], tmp_path, tmp_path / "c",
                                        rennen_funktion=lambda jahr: [(1, "A"), (2, "B"), (3, "C")],
                                        extraktions_funktion=scheitert_bei_rennen_2)
    assert protokoll["status"].tolist() == ["ok", "error", "ok"]
    assert (tmp_path / "2024_01.parquet").exists() and not (tmp_path / "2024_02.parquet").exists()
    assert "DataNotLoadedError" in protokoll.loc[1, "message"]


def test_leeres_rennen_wird_notiert_aber_nicht_gespeichert(tmp_path):
    protokoll = alle_rennen_extrahieren([2024], tmp_path, tmp_path / "c", rennen_funktion=lambda jahr: [(1, "A")],
                                        extraktions_funktion=lambda jahr, rennnummer: pd.DataFrame())
    assert protokoll["status"].tolist() == ["empty"] and not list(tmp_path.glob("*.parquet"))


def test_bei_der_abrufgrenze_wird_gewartet_und_wiederholt(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extraktion.WARTEZEIT_BEI_ABRUFGRENZE", 0)
    aufrufe = []

    def klappt_beim_dritten_mal(jahr, rennnummer):
        aufrufe.append(rennnummer)
        if len(aufrufe) < 3:
            raise RateLimitExceededError("any API: 500 calls/h")   # Text ohne das Wort "rate"
        return _kuenstliche_tabelle(jahr, rennnummer)
    protokoll = alle_rennen_extrahieren([2024], tmp_path, tmp_path / "c", rennen_funktion=lambda jahr: [(1, "A")],
                                        extraktions_funktion=klappt_beim_dritten_mal)
    assert protokoll["status"].tolist() == ["ok"] and len(aufrufe) == 3


def test_abrufgrenze_beim_rennkalender_bricht_den_lauf_nicht_ab(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extraktion.WARTEZEIT_BEI_ABRUFGRENZE", 0)
    versuche = []

    def rennkalender(jahr):
        versuche.append(jahr)
        if len(versuche) == 1:
            raise RateLimitExceededError("any API: 500 calls/h")
        return [(1, "A")]
    protokoll = alle_rennen_extrahieren([2024], tmp_path, tmp_path / "c", rennen_funktion=rennkalender,
                                        extraktions_funktion=lambda jahr, rennnummer: _kuenstliche_tabelle(jahr, rennnummer))
    assert protokoll["status"].tolist() == ["ok"]


def test_dauerhafter_fehler_beim_rennkalender_wird_notiert_und_das_naechste_jahr_laeuft(tmp_path, monkeypatch):
    monkeypatch.setattr("src.extraktion.WARTEZEIT_BEI_ABRUFGRENZE", 0)

    def rennkalender(jahr):
        if jahr == 2023:
            raise RuntimeError("Schedule kaputt")
        return [(1, "A")]
    protokoll = alle_rennen_extrahieren([2023, 2024], tmp_path, tmp_path / "c", rennen_funktion=rennkalender,
                                        extraktions_funktion=lambda jahr, rennnummer: _kuenstliche_tabelle(jahr, rennnummer))
    assert protokoll["status"].tolist() == ["error", "ok"] and "Schedule kaputt" in protokoll.loc[0, "message"]


@pytest.mark.network
def test_echtes_rennen_bahrain_2024(tmp_path):
    fastf1.Cache.enable_cache(str(tmp_path))
    tabelle = sitzung_extrahieren(2024, 1)
    assert 300 <= len(tabelle) <= 440
    assert list(tabelle.columns) == list(BESCHREIBENDE_SPALTEN) + merkmalsspalten()
    assert not tabelle[merkmalsspalten()].isna().any().any() and "VER" in set(tabelle["driver"])


def _sekunden(werte):
    return pd.to_timedelta(werte, unit="s")


def test_abstand_ist_die_zeit_seit_ein_anderes_auto_die_linie_ueberquert_hat():
    runden = pd.DataFrame({
        "Driver": ["A", "B", "A", "B"],
        "LapNumber": [1, 1, 2, 2],
        "LapStartTime": _sekunden([0.0, 0.5, 90.0, 92.0]),
        "Time": _sekunden([90.0, 92.0, 180.0, 181.0]),
    })
    abstaende = abstand_zum_vordermann(runden)
    # B startet Runde 2 bei 92,0; zuletzt überquerte A bei 90,0 die Linie -> 2,0 s
    assert abstaende.iloc[3] == pytest.approx(2.0)
    # A startet Runde 2 bei 90,0; B war bei 0,5 nur am Start von Runde 1, das ist kein Rundenende
    assert np.isnan(abstaende.iloc[2])
    # erste Runde: niemand hat vorher eine Runde beendet
    assert np.isnan(abstaende.iloc[0])


def test_abstand_zaehlt_eigene_ueberquerungen_nicht():
    runden = pd.DataFrame({
        "Driver": ["A", "A", "B"],
        "LapNumber": [1, 2, 1],
        "LapStartTime": _sekunden([0.0, 90.0, 85.0]),
        "Time": _sekunden([90.0, 180.0, 175.0]),
    })
    abstaende = abstand_zum_vordermann(runden)
    # A startet Runde 2 bei 90; davor hat nur A selbst die Linie überquert -> kein Vordermann bekannt
    assert np.isnan(abstaende.iloc[1])


def _lauf_merken(gesehen):
    def lauf(jahre, zielordner=None, zwischenspeicher=None, neu_laden=False, rennen_funktion=None,
             extraktions_funktion=None):
        gesehen.update(jahre=jahre, zielordner=zielordner, extraktions_funktion=extraktions_funktion)
        return pd.DataFrame(columns=PROTOKOLL_SPALTEN)
    return lauf


def test_aufruf_reicht_sitzung_und_zielordner_weiter(tmp_path, monkeypatch):
    gesehen = {}
    monkeypatch.setattr(extraktion, "alle_rennen_extrahieren", _lauf_merken(gesehen))
    extraktion.main(["--jahre", "2019", "--sitzung", "Q", "--zielordner", str(tmp_path / "q"),
                     "--protokoll", str(tmp_path / "log.csv")])
    assert gesehen["jahre"] == [2019] and gesehen["zielordner"] == tmp_path / "q"
    assert gesehen["extraktions_funktion"].keywords["sitzung"] == "Q"
    assert gesehen["extraktions_funktion"].keywords["mindest_saubere_runden"] == extraktion.MINDEST_SAUBERE_RUNDEN_QUALIFYING
    assert (tmp_path / "log.csv").exists()


def test_aufruf_mit_abstaenden_laedt_nur_die_abstaende(tmp_path, monkeypatch):
    gesehen = {}
    monkeypatch.setattr(extraktion, "alle_rennen_extrahieren", _lauf_merken(gesehen))
    extraktion.main(["--jahre", "2022", "--abstaende", "--zielordner", str(tmp_path / "t"),
                     "--protokoll", str(tmp_path / "l.csv")])
    assert gesehen["extraktions_funktion"].func is extraktion.abstaende_einer_sitzung


def test_aufruf_lehnt_unbekannte_sitzung_ab(tmp_path, monkeypatch):
    monkeypatch.setattr(extraktion, "alle_rennen_extrahieren", lambda *argumente, **schluesselwoerter: pytest.fail("darf nicht laden"))
    with pytest.raises(SystemExit):
        extraktion.main(["--sitzung", "q", "--zielordner", str(tmp_path), "--protokoll", str(tmp_path / "l.csv")])


def test_abstand_uebergeht_runden_ohne_zeiten():
    runden = pd.DataFrame({
        "Driver": ["A", "B", "B"],
        "LapNumber": [1, 1, 2],
        "LapStartTime": _sekunden([0.0, 1.0, np.nan]),
        "Time": _sekunden([90.0, np.nan, 185.0]),
    })
    abstaende = abstand_zum_vordermann(runden)
    assert np.isnan(abstaende.iloc[2])                       # ohne Startzeit kein Abstand
    assert np.isnan(abstaende.iloc[0]) and np.isnan(abstaende.iloc[1])
