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


def test_alle_blas_threadgrenzen_werden_gesetzt(monkeypatch):
    """loky setzt nicht gesetzte Namen im Worker auf Kerne // Prozesse: deshalb müssen alle gängigen Namen auf 2 stehen,
    auch wenn sie vorher anders standen."""
    import os
    namen = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    for n in namen:
        monkeypatch.setenv(n, "17")          # monkeypatch stellt am Ende den alten Stand wieder her
    zelle1 = [z for z in nbformat.read(NOTEBOOK, as_version=4).cells if z.get("id") == "a9a0e8ed"][0].source
    exec(compile(zelle1, "<zelle 1>", "exec"), {"__name__": "x"})
    assert {n: os.environ[n] for n in namen} == {n: "2" for n in namen}


def test_saliency_zelle_beendet_vorher_die_loky_worker():
    """Die Saliency trainiert im Kernel; leerlaufende Worker aus 8.5 dürfen dann keine GPU-Kontexte mehr halten."""
    zellen = [z.source for z in nbformat.read(NOTEBOOK, as_version=4).cells if z.cell_type == "code" and "saliency_rechnen(runden_b" in z.source]
    assert len(zellen) == 1
    quelle = zellen[0]
    assert "get_reusable_executor().shutdown(wait=True)" in quelle
    assert quelle.index("shutdown(wait=True)") < quelle.index("saliency_rechnen(runden_b")


def test_abbildung_zeigt_nur_und_exportiert_nichts(monkeypatch, tmp_path):
    """Kein Dateiexport, kein figures-Ordner; ohne Chrome bleibt es beim interaktiven Renderer."""
    import plotly.graph_objects as go
    import plotly.io as pio
    aufrufe = []
    monkeypatch.setattr(go.Figure, "write_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Kaleido benötigt Chrome")))
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: aufrufe.append(k))
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    abbildung = go.Figure(go.Scatter(x=[1, 2], y=[1, 2]))
    nb["abbildung_zeigen"](abbildung, "1.1", "Ein Titel")          # darf nicht werfen
    assert aufrufe == [{}] and abbildung.layout.title.text == "Abbildung 1.1: Ein Titel"
    assert not (tmp_path / "figures").exists()


def test_stil_einrichten_png_renderer_mit_rueckfall(monkeypatch):
    import plotly.graph_objects as go
    import plotly.io as pio
    nb = funktionen_laden()
    vorher = pio.renderers.default
    try:
        monkeypatch.setattr(pio, "to_image", lambda *a, **k: b"png")
        nb["stil_einrichten"]()
        assert pio.renderers.default == "plotly_mimetype+png"
        monkeypatch.setattr(pio, "to_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kein Chrome")))
        nb["stil_einrichten"]()
        assert pio.renderers.default == "plotly_mimetype"          # kein Absturz ohne Chrome
        # show mit defektem png-renderer: zweiter versuch mit plotly_mimetype
        aufrufe = []

        def show(self, *a, **k):
            aufrufe.append(k)
            if not k:
                raise RuntimeError("png fehlgeschlagen")
        monkeypatch.setattr(go.Figure, "show", show)
        nb["abbildung_zeigen"](go.Figure(), "1.1", "T")
        assert aufrufe == [{}, {"renderer": "plotly_mimetype"}]
    finally:
        pio.renderers.default = vorher


def test_notebook_enthaelt_keinen_dateiexport_und_keinen_verweis_auf_protokoll():
    quelle = "\n".join(z.source for z in nbformat.read(NOTEBOOK, as_version=4).cells)
    for text in ("write_image", "ABGABE_PNG", "PNG_AN", "/ \"figures\"", "protokoll.md", "server.md", "README"):
        assert text not in quelle, text


def test_zwischenspeichern_legt_ordner_erst_beim_schreiben_an(tmp_path):
    ziel = tmp_path / "neu"
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(ziel)})
    assert not ziel.exists()
    nb["zwischenspeichern"]("q", lambda: pd.DataFrame({"a": [1]}))
    assert (ziel / "q.parquet").exists()


def test_notebook_importiert_nichts_aus_src():
    quelltext = "\n".join(z.source for z in nbformat.read(NOTEBOOK, as_version=4).cells if z.cell_type == "code")
    assert "from src" not in quelltext and "import src" not in quelltext


# ---------------------------------------------------------------- Kapitel 2: Extraktion und Rohdaten
import numpy as np  # noqa: E402

import src.aufbereitung as aufbereitung_alt  # noqa: E402
import src.extraktion as extraktion_alt  # noqa: E402
from tests.test_extraktion import _kuenstliche_tabelle  # noqa: E402


def _autodaten(punkte=320, seed=0, mit_drs=True):
    zufall = np.random.default_rng(seed)
    daten = pd.DataFrame({
        "Distance": np.cumsum(zufall.uniform(10, 20, punkte)),
        "Speed": zufall.uniform(80, 330, punkte),
        "Throttle": zufall.uniform(0, 100, punkte),
        "Brake": zufall.random(punkte) > 0.7,
        "nGear": zufall.integers(1, 9, punkte),
    })
    if mit_drs:
        daten["DRS"] = zufall.choice([0, 1, 8, 10, 12, 14], punkte)
    return daten


def test_rundenmerkmale_wie_src(nb):
    for seed in range(3):
        daten = _autodaten(seed=seed)
        np.testing.assert_array_equal(nb["rundenmerkmale"](daten), extraktion_alt.rundenmerkmale(daten))
    assert nb["rundenmerkmale"](daten).shape == (1605,)
    assert nb["rundenmerkmale"](_autodaten(punkte=50)) is None
    mit_luecke = _autodaten()
    mit_luecke.loc[7, "Speed"] = np.nan
    assert nb["rundenmerkmale"](mit_luecke) is None
    keine_strecke = _autodaten()
    keine_strecke["Distance"] = 0.0
    assert nb["rundenmerkmale"](keine_strecke) is None


def test_drs_sektorzeiten_und_ausduennen_wie_src(nb):
    daten = _autodaten()
    assert nb["anteil_drs_offen"](daten) == extraktion_alt.anteil_drs_offen(daten)
    assert np.isnan(nb["anteil_drs_offen"](_autodaten(mit_drs=False)))
    runde = pd.Series({"Sector1Time": pd.Timedelta(seconds=28.5), "Sector2Time": pd.NaT, "Sector3Time": pd.Timedelta(seconds=30),
                       "SpeedI1": 280.0, "SpeedI2": np.nan, "SpeedFL": 300, "SpeedST": 310.0})
    erwartet = extraktion_alt.sektorzeiten_und_speedtraps(runde)
    ist = nb["sektorzeiten_und_speedtraps"](runde)
    np.testing.assert_array_equal(np.array(ist), np.array(erwartet))
    assert len(ist) == 7 and ist[0] == 28.5 and np.isnan(ist[1])
    runden = pd.DataFrame({"lap_number": np.arange(60)[::-1], "x": np.arange(60)})
    for hoechstens in (22, 10, 100):
        pd.testing.assert_frame_equal(nb["runden_gleichmaessig_ausduennen"](runden, hoechstens),
                                      extraktion_alt.runden_gleichmaessig_ausduennen(runden, hoechstens))
    assert len(nb["runden_gleichmaessig_ausduennen"](runden)) == 22


def test_extraktionskonstanten_wie_src(nb):
    for name in ["MINDEST_MESSPUNKTE", "MINDEST_SAUBERE_RUNDEN_RENNEN", "WARTEZEIT_BEI_ABRUFGRENZE",
                 "VERSUCHE_BEI_ABRUFGRENZE", "DRS_OFFEN_AB_CODE"]:
        assert nb[name] == getattr(extraktion_alt, name)
    import src.konstanten as k
    assert nb["SCHNELLE_RUNDE_FAKTOR"] == k.SCHNELLE_RUNDE_FAKTOR
    assert nb["BESCHREIBENDE_SPALTEN"] == k.BESCHREIBENDE_SPALTEN


class _RundeSerie(pd.Series):
    @property
    def _constructor(self):
        return _RundeSerie

    @property
    def _constructor_expanddim(self):
        return _Runden

    def get_car_data(self):
        daten = _AUTODATEN[(self["Driver"], int(self["LapNumber"]))]
        if daten is None:
            raise RuntimeError("keine Telemetrie")
        return type("Auto", (), {"add_distance": lambda s: daten})()


class _Runden(pd.DataFrame):
    @property
    def _constructor(self):
        return _Runden

    @property
    def _constructor_sliced(self):
        return _RundeSerie

    def pick_wo_box(self):
        return self

    def pick_track_status(self, status):
        return self

    def pick_quicklaps(self, faktor):
        return self


_AUTODATEN: dict = {}


def _attrappen_sitzung(monkeypatch, runden_je_fahrer=30, kaputte_runde=(("BBB", 3), ("BBB", 5))):
    """Eine künstliche FastF1-Sitzung mit zwei Fahrern; eine Runde ohne Telemetrie, eine mit zu wenig Messpunkten."""
    _AUTODATEN.clear()
    zeilen = []
    for nummer, fahrer in enumerate(("AAA", "BBB")):
        for runde in range(1, runden_je_fahrer + 1):
            zeilen.append(dict(Driver=fahrer, LapNumber=float(runde), LapTime=pd.Timedelta(seconds=90 + runde * 0.1),
                               Compound="SOFT", TyreLife=float(runde), Stint=1.0,
                               Sector1Time=pd.Timedelta(seconds=28), Sector2Time=pd.Timedelta(seconds=32),
                               Sector3Time=pd.NaT, SpeedI1=250.0, SpeedI2=270.0, SpeedFL=290.0, SpeedST=np.nan))
            _AUTODATEN[(fahrer, runde)] = _autodaten(seed=100 * nummer + runde)
    _AUTODATEN[kaputte_runde[0]] = None
    _AUTODATEN[kaputte_runde[1]] = _autodaten(punkte=40)

    class Sitzung:
        laps = _Runden(zeilen)
        results = pd.DataFrame({"Abbreviation": ["AAA", "BBB"], "TeamName": ["Ferrari", "Alfa Romeo"]})
        event = {"EventName": "Testrennen"}

        def load(self, **schluesselwoerter):
            assert schluesselwoerter["telemetry"] is True

    import fastf1
    monkeypatch.setattr(fastf1, "get_session", lambda jahr, nummer, sitzung: Sitzung())


def test_sitzung_extrahieren_wie_src(nb, monkeypatch):
    _attrappen_sitzung(monkeypatch)
    erwartet = extraktion_alt.sitzung_extrahieren(2024, 5, mindest_saubere_runden=10)
    ist = nb["sitzung_extrahieren"](2024, 5, mindest_saubere_runden=10)
    assert len(ist) == 2 * 22 - 2 and list(ist.columns) == list(erwartet.columns)
    pd.testing.assert_frame_equal(ist, erwartet)
    assert ist["team"].tolist()[0] == "Ferrari" and ist["race_id"].iat[0] == "2024-05"
    assert {3, 5}.isdisjoint(ist.loc[ist["driver"] == "BBB", "lap_number"])   # Runden ohne brauchbare Telemetrie fehlen
    assert {3, 5} <= set(ist.loc[ist["driver"] == "AAA", "lap_number"])
    # zu wenige saubere Runden: leere Tabelle mit denselben Spalten
    leer = nb["sitzung_extrahieren"](2024, 5)
    assert len(leer) == 0 and list(leer.columns) == list(erwartet.columns)
    pd.testing.assert_frame_equal(leer, extraktion_alt.sitzung_extrahieren(2024, 5))


def test_rennen_des_jahres_wie_src(nb, monkeypatch):
    import fastf1
    kalender = pd.DataFrame({"RoundNumber": [1, 2, 3], "EventName": ["A", "B", "C"],
                             "EventDate": ["2022-03-20", "2022-03-27", "2200-01-01"]})
    monkeypatch.setattr(fastf1, "get_event_schedule", lambda jahr, include_testing: kalender)
    assert nb["rennen_des_jahres"](2022) == extraktion_alt.rennen_des_jahres(2022) == [(1, "A"), (2, "B")]


def _lauf(nb_namensraum, tmp_path, kalender, sitzung, **schluesselwoerter):
    nb_namensraum["rennen_des_jahres"] = kalender
    nb_namensraum["sitzung_extrahieren"] = sitzung
    return nb_namensraum["alle_rennen_extrahieren"](**schluesselwoerter)


def test_extraktion_ueberspringt_vorhandene_und_protokolliert_kaputte(tmp_path):   # Review Focus 4
    nb = funktionen_laden()
    (tmp_path / "2022_01.parquet").write_bytes(b"x")
    geladen = []

    def sitzung(jahr, rennnummer):
        geladen.append((jahr, rennnummer))
        if rennnummer == 2:
            raise RuntimeError("DataNotLoadedError: halbe Telemetrie")
        return _kuenstliche_tabelle(jahr, rennnummer)

    protokoll = _lauf(nb, tmp_path, lambda jahr: [(1, "A"), (2, "B"), (3, "C")], sitzung,
                      jahre=[2022], zielordner=tmp_path, zwischenspeicher=tmp_path / "c")
    assert geladen == [(2022, 2), (2022, 3)]
    assert protokoll.set_index("round").loc[2, "status"] != "ok"
    assert protokoll["status"].tolist() == ["skipped_exists", "error", "ok"]
    assert "DataNotLoadedError" in protokoll.set_index("round").loc[2, "message"]
    assert (tmp_path / "2022_03.parquet").exists() and not (tmp_path / "2022_02.parquet").exists()
    assert (tmp_path / "2022_01.parquet").read_bytes() == b"x"


def test_extraktion_protokoll_wie_src_fuer_leere_fehler_und_abrufgrenze(tmp_path):
    from fastf1.exceptions import RateLimitExceededError
    aufrufe = {"neu": [], "alt": []}

    def sitzung_fuer(art):
        def sitzung(jahr, rennnummer):
            aufrufe[art].append(rennnummer)
            if rennnummer == 2:
                return pd.DataFrame()                       # leeres Rennen
            if rennnummer == 3:
                raise RuntimeError("kaputt")
            if rennnummer == 4 and aufrufe[art].count(4) < 3:
                raise RateLimitExceededError("any API: 500 calls/h")
            return _kuenstliche_tabelle(jahr, rennnummer)
        return sitzung

    def kalender(jahr):
        if jahr == 2023:
            raise RuntimeError("Schedule kaputt")
        return [(1, "A"), (2, "B"), (3, "C"), (4, "D")]

    nb = funktionen_laden()
    nb["WARTEZEIT_BEI_ABRUFGRENZE"] = 0
    ist = _lauf(nb, tmp_path, kalender, sitzung_fuer("neu"), jahre=[2023, 2024],
                zielordner=tmp_path / "neu", zwischenspeicher=tmp_path / "c1")
    saved = (extraktion_alt.rennen_des_jahres, extraktion_alt.sitzung_extrahieren, extraktion_alt.WARTEZEIT_BEI_ABRUFGRENZE)
    try:
        extraktion_alt.WARTEZEIT_BEI_ABRUFGRENZE = 0
        erwartet = extraktion_alt.alle_rennen_extrahieren([2023, 2024], tmp_path / "alt", tmp_path / "c2",
                                                          rennen_funktion=kalender,
                                                          extraktions_funktion=sitzung_fuer("alt"))
    finally:
        (extraktion_alt.rennen_des_jahres, extraktion_alt.sitzung_extrahieren,
         extraktion_alt.WARTEZEIT_BEI_ABRUFGRENZE) = saved
    pd.testing.assert_frame_equal(ist, erwartet)
    assert ist["status"].tolist() == ["error", "ok", "empty", "error", "ok"]
    assert aufrufe["neu"] == aufrufe["alt"] and aufrufe["neu"].count(4) == 3
    assert sorted(p.name for p in (tmp_path / "neu").glob("*.parquet")) == ["2024_01.parquet", "2024_04.parquet"]


def test_extraktion_schreibt_protokolldatei_nur_auf_wunsch(tmp_path):
    nb = funktionen_laden()
    _lauf(nb, tmp_path, lambda jahr: [(1, "A")], lambda jahr, nummer: _kuenstliche_tabelle(jahr, nummer),
          jahre=[2024], zielordner=tmp_path / "f", zwischenspeicher=tmp_path / "c")
    assert not list(tmp_path.glob("*.csv"))
    _lauf(nb, tmp_path, lambda jahr: [(1, "A")], lambda jahr, nummer: _kuenstliche_tabelle(jahr, nummer),
          jahre=[2024], zielordner=tmp_path / "f", zwischenspeicher=tmp_path / "c", protokolldatei=tmp_path / "log.csv")
    assert pd.read_csv(tmp_path / "log.csv")["status"].tolist() == ["skipped_exists"]


def _merkmalsdateien(ordner):
    zufall = np.random.default_rng(3)
    for jahr, runde in ((2022, 2), (2022, 1), (2023, 1)):
        tabelle = _kuenstliche_tabelle(jahr, runde)
        tabelle = tabelle.assign(race_id=f"{jahr}-{runde:02d}", year=jahr, round=runde)
        tabelle = pd.concat([tabelle] * 4, ignore_index=True)
        tabelle["driver"] = ["AAA", "BBB"] * 6
        tabelle["team"] = ["Alfa Romeo", "Ferrari"] * 6
        tabelle["lap_number"] = np.repeat(np.arange(6), 2) + 1
        tabelle["speed_000"] = zufall.random(len(tabelle))
        tabelle.to_parquet(ordner / f"{jahr}_{runde:02d}.parquet", index=False)


@pytest.mark.parametrize("probelauf", [False, True])
def test_merkmale_laden_wie_src(tmp_path, monkeypatch, probelauf):
    _merkmalsdateien(tmp_path)
    monkeypatch.setenv("F1_PROBELAUF", "1" if probelauf else "0")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"} if probelauf else None)
    ist = nb["merkmale_laden"](tmp_path)
    pd.testing.assert_frame_equal(ist, aufbereitung_alt.merkmale_laden(tmp_path))
    assert (ist["team"] == "Sauber").sum() > 0 and "team_raw" in ist
    assert len(ist) == (12 if probelauf else 36)
    with pytest.raises(FileNotFoundError):
        nb["merkmale_laden"](tmp_path / "leer")


def test_datenuebersicht_und_geeignete_fahrer_wie_src(nb, tmp_path):
    _merkmalsdateien(tmp_path)
    runden = aufbereitung_alt.merkmale_laden(tmp_path)
    erwartet = aufbereitung_alt.datenuebersicht(runden, mindestrunden=10)
    ist = nb["datenuebersicht"](runden, mindestrunden=10)
    assert ist.keys() == erwartet.keys()
    for schluessel in erwartet:
        pd.testing.assert_frame_equal(ist[schluessel], erwartet[schluessel])
    assert nb["geeignete_fahrer"](runden, 10, 2) == aufbereitung_alt.geeignete_fahrer(runden, 10, 2)


def test_extraktionsschalter_nur_auf_wunsch():
    assert funktionen_laden()["EXTRAKTION"] is False
    assert funktionen_laden({"ABGABE_EXTRAKTION": "1"})["EXTRAKTION"] is True
    assert funktionen_laden({"ABGABE_EXTRAKTION": "0"})["EXTRAKTION"] is False


def _zellen():
    return nbformat.read(NOTEBOOK, as_version=4).cells


def test_funktionszellen_haben_keine_nebenwirkungen_beim_laden(nb):
    for name in ("rohe_runden", "protokoll_extraktion"):
        assert name not in nb
    quellen = [z.source for z in _zellen() if z.cell_type == "code" and "funktionen" in z.metadata.get("tags", [])]
    for quelle in quellen:
        zeilen_ohne_einzug = [z for z in quelle.splitlines() if z and not z[0].isspace()]
        for zeile in zeilen_ohne_einzug:
            assert not zeile.startswith(("rohe_runden", "alle_rennen_extrahieren(", "merkmale_laden(", "display("))


def test_ausfuehrungszellen_ohne_tag_und_extraktion_nur_mit_schalter():
    code = [z for z in _zellen() if z.cell_type == "code"]
    ausfuehrung = [z for z in code if "alle_rennen_extrahieren(" in z.source and "def " not in z.source]
    assert len(ausfuehrung) == 1 and "funktionen" not in ausfuehrung[0].metadata.get("tags", [])
    quelle = ausfuehrung[0].source
    assert "if EXTRAKTION" in quelle and quelle.index("if EXTRAKTION") < quelle.index("alle_rennen_extrahieren(")
    laden = [z for z in code if "rohe_runden = merkmale_laden()" in z.source]
    assert len(laden) == 1 and "funktionen" not in laden[0].metadata.get("tags", [])
    gesamt = "\n".join(z.source for z in code)
    assert "F1_USERNAME" in gesamt                                   # nur der Name der Variablen, nie ein Wert
    assert "os.environ[\"F1_PASSWORD\"] =" not in gesamt and "F1_PASSWORD=" not in gesamt


def test_kapitel_1_und_2_stehen_im_notebook():
    markdown = "\n".join(z.source for z in _zellen() if z.cell_type == "markdown")
    for text in ("## 1. Fragestellung und Aufbau", "## 2. Rohdaten", "Stufe A", "Stufe B", "Stufe C", "Zufall",
                 "Kontrollmodell", "source ~/.f1env", "FastF1"):
        assert text in markdown
    abbildungen = [z.source for z in _zellen() if z.cell_type == "code" and "abbildung_zeigen(" in z.source
                   and "def " not in z.source]
    nummern = [n for quelle in abbildungen for n in __import__("re").findall(r'abbildung_zeigen\(\w+, "(2\.\d+)"', quelle)]
    assert nummern == [f"2.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 6


def test_deutsche_zahl(nb):
    assert nb["deutsche_zahl"](34204) == "34.204"
    assert nb["deutsche_zahl"](0.987, 2) == "0,99"
    assert nb["deutsche_zahl"](3.26, 1, mit_vorzeichen=True) == "+3,3"
    assert nb["deutsche_zahl"](-1.8, 1, mit_vorzeichen=True) == "-1,8"


def test_abbruch_beim_schreiben_hinterlaesst_keine_zieldatei(tmp_path, monkeypatch):
    nb = funktionen_laden()

    def schreibt_halb(self, pfad, *argumente, **schluesselwoerter):
        open(pfad, "wb").write(b"halb")
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", schreibt_halb)
    with pytest.raises(KeyboardInterrupt):
        _lauf(nb, tmp_path, lambda jahr: [(1, "A")], lambda jahr, nummer: _kuenstliche_tabelle(jahr, nummer),
              jahre=[2024], zielordner=tmp_path / "f", zwischenspeicher=tmp_path / "c")
    assert not (tmp_path / "f" / "2024_01.parquet").exists()
    monkeypatch.undo()
    protokoll = _lauf(nb, tmp_path, lambda jahr: [(1, "A")], lambda jahr, nummer: _kuenstliche_tabelle(jahr, nummer),
                      jahre=[2024], zielordner=tmp_path / "f", zwischenspeicher=tmp_path / "c")
    assert protokoll["status"].tolist() == ["ok"] and not list((tmp_path / "f").glob("*.tmp"))


def test_hovertemplates_enthalten_keinen_python_code():
    for zelle in _zellen():
        if zelle.cell_type == "code":
            for vorlage in __import__("re").findall(r'hovertemplate="([^"]*)"', zelle.source):
                assert "deutsche_zahl" not in vorlage and "(" not in vorlage.replace("<extra></extra>", "")


# ---- Kapitel 3: Aufbereitung, Kontrollmerkmale, Teilungen ----

def test_aufbereitung_gleich_wie_im_projekt(nb):
    from src.aufbereitung import aufbereiten
    from tests.kuenstliche_daten import kuenstliche_runden
    roh = kuenstliche_runden(anzahl_rennen=6, fahrersignal=2.0)
    pd.testing.assert_frame_equal(nb["aufbereiten"](roh).reset_index(drop=True), aufbereiten(roh).reset_index(drop=True))
    pd.testing.assert_frame_equal(nb["aufbereiten"](roh, kraftstoff_trend=False).reset_index(drop=True),
                                  aufbereiten(roh, kraftstoff_trend=False).reset_index(drop=True))


def test_einzelne_aufbereitungsschritte_gleich_wie_im_projekt(nb):
    import src.aufbereitung as projekt
    from tests.kuenstliche_daten import kuenstliche_runden
    roh = kuenstliche_runden(anzahl_rennen=6, fahrersignal=2.0)
    roh["brk_mean"], roh["gear_changes"] = 0.1, 5.0
    roh.loc[roh.index[:3], "brk_mean"] = 0.9                        # drei Runden mit Sensorausfall
    for name in ("runden_mit_sensorausfall_entfernen", "unpassende_runden_entfernen", "gas_normieren",
                 "rennmittel_abziehen", "rennverlauf_abziehen", "teammittel_abziehen"):
        pd.testing.assert_frame_equal(nb[name](roh).reset_index(drop=True), getattr(projekt, name)(roh).reset_index(drop=True))
    assert len(nb["runden_mit_sensorausfall_entfernen"](roh)) == len(roh) - 3
    np.testing.assert_array_equal(nb["merkmalsmatrix"](roh), projekt.merkmalsmatrix(roh))
    np.testing.assert_array_equal(nb["merkmalsmatrix"](roh, ("speed", "gear")), projekt.merkmalsmatrix(roh, ("speed", "gear")))
    assert nb["geeignete_fahrer"](roh, 10, 2) == projekt.geeignete_fahrer(roh, 10, 2)


def test_kontrollmatrix_nur_reifen_und_runde(nb):
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden()
    runden.loc[runden.index[:4], ["tyre_life", "lap_number"]] = np.nan
    runden.loc[runden.index[4:6], "compound"] = "None"
    m = nb["kontrollmatrix"](runden)
    assert m.shape == (len(runden), 8) and not np.isnan(m).any()
    assert (m[:, :6].sum(axis=1) == 1).all()                         # genau eine Reifenmischung je Runde
    assert m[4, 5] == 1                                              # "None" zählt als UNKNOWN
    sektor = runden.assign(sector1_s=runden["sector1_s"] + 50, trap_st=0.0, drs_open=1.0)
    np.testing.assert_array_equal(nb["kontrollmatrix"](sektor), m)   # Sektorzeiten, Traps, DRS gehen nicht ein


def test_tuning_rennen_und_teilungen_gleich_wie_im_projekt(nb):
    import src.aufteilung as projekt_teilung
    import src.einstellungen_waehlen as projekt_tuning
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=9, rennen_je_jahr=3)

    def gleich(a, b):
        a, b = list(a), list(b)
        assert len(a) == len(b) > 0
        for (training_a, test_a), (training_b, test_b) in zip(a, b):
            np.testing.assert_array_equal(training_a, training_b)
            np.testing.assert_array_equal(test_a, test_b)

    assert nb["tuning_rennen_waehlen"](runden, je_jahr=1) == projekt_tuning.tuning_rennen_waehlen(runden, je_jahr=1)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    gleich(nb["je_rennen_ein_test"](runden), projekt_teilung.je_rennen_ein_test(runden))
    gleich(nb["rennen_in_gruppen"](runden, 3), projekt_teilung.rennen_in_gruppen(runden, 3))
    gleich([nb["nach_saison"](runden, [2022, 2023], 2024)], [projekt_teilung.nach_saison(runden, [2022, 2023], 2024)])
    gleich(nb["aufteilungen_tuning"](runden, tuning), projekt_tuning.aufteilungen_tuning(runden, tuning))
    gleich(nb["aufteilungen_bewertung"](runden, tuning), projekt_tuning.aufteilungen_bewertung(runden, tuning))
    for _, test in nb["aufteilungen_bewertung"](runden, tuning):
        assert not set(runden["race_id"].to_numpy()[test]) & set(tuning)       # Tuning-Rennen sind nie Testrennen


def test_pruefe_keine_ueberschneidung_bricht_bei_gemeinsamem_rennen_ab(nb):
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden()
    zufaellig = np.arange(len(runden))
    with pytest.raises(AssertionError):
        nb["pruefe_keine_ueberschneidung"](runden, zufaellig[::2], zufaellig[1::2])


def test_teamrelative_merkmale_gleich_wie_im_projekt(nb):
    from src.aufbereitung import teamrelative_merkmale
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=4, teamsignal=1.5)
    fahrer = ["AAA", "CCC"]
    pd.testing.assert_frame_equal(nb["teamrelative_merkmale"](runden, fahrer), teamrelative_merkmale(runden, fahrer))


def test_kapitel_3_im_notebook_ohne_src_import_und_mit_nummerierten_abbildungen():
    import re
    zellen = nbformat.read(NOTEBOOK, as_version=4).cells
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    for text in ("## 3. Aufbereitung", "Kapitel 6.1", "Kontrollmodell"):
        assert text in markdown
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    ohne_tag = [z.source for z in zellen if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(3\.\d+)"', quelle)]
    assert nummern == [f"3.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 5
    assert "Rang der Fahrer" not in markdown and "prepared.parquet" not in "\n".join(code)


# ---- Kapitel 4: die drei Modelle und das Tuning ----

def _kleine_cnn_daten():
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=4, fahrersignal=3.0, runden_je_fahrer=8)
    return runden, runden[[c for c in runden.columns if c.split("_")[0] in ("speed", "throttle", "brake", "gear")
                           and c.split("_")[-1].isdigit()]].to_numpy(dtype=float), runden["driver"].to_numpy()


def test_lda_und_forest_sagen_dasselbe_vorher_wie_im_projekt(nb):
    from src.modelle import modelle_erzeugen as projekt_modelle
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=6, fahrersignal=2.0)
    merkmale, fahrer = nb["merkmalsmatrix"](runden), runden["driver"].to_numpy()
    rennen = runden["race_id"].to_numpy()
    training, test = np.flatnonzero(rennen != "2023-03"), np.flatnonzero(rennen == "2023-03")
    eigene, projekt = nb["modelle_erzeugen"](), projekt_modelle()
    assert list(eigene) == ["lda", "forest"]
    for name in ("lda", "forest"):
        a = eigene[name].fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
        b = projekt[name].fit(merkmale[training], fahrer[training]).predict_proba(merkmale[test])
        np.testing.assert_allclose(a, b, atol=1e-10)


def test_cnn_laeuft_ohne_cuda_auf_der_cpu(monkeypatch):       # Review Focus 5
    torch = pytest.importorskip("torch")
    nb = funktionen_laden()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, X, y = _kleine_cnn_daten()
    modell = nb["CnnKlassifikator"](breite=1, epochen=1).fit(X, y)
    assert modell.predict_proba(X).shape == (len(X), len(set(y)))
    assert str(modell._geraet()) == "cpu"


def test_cnn_gleich_wie_im_projekt_auf_der_cpu():
    pytest.importorskip("torch")
    from src.cnn import CnnKlassifikator as Projekt
    nb = funktionen_laden()
    _, X, y = _kleine_cnn_daten()
    einstellung = dict(breite=1, epochen=2, geraet="cpu", stapelgroesse=16)
    a = nb["CnnKlassifikator"](**einstellung).fit(X, y).predict_proba(X)
    b = Projekt(**einstellung).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert nb["CnnKlassifikator"]().get_params() == Projekt().get_params()


def test_cnn_hilfsfunktionen_gleich_wie_im_projekt():
    pytest.importorskip("torch")
    import src.cnn as projekt
    nb = funktionen_laden()
    _, X, y = _kleine_cnn_daten()
    np.testing.assert_array_equal(nb["rundenprofile"](X), projekt.rundenprofile(X))
    np.testing.assert_allclose(nb["glaetten"](X), projekt.glaetten(X))
    np.testing.assert_allclose(nb["glaetten"](X, fenster=1), projekt.glaetten(X, fenster=1))
    einstellung = dict(breite=1, epochen=1, geraet="cpu", stapelgroesse=16)
    eigenes = nb["CnnKlassifikator"](**einstellung).fit(X, y)
    fremdes = projekt.CnnKlassifikator(**einstellung).fit(X, y)
    np.testing.assert_allclose(nb["kanal_abdecken"](X, "gear", eigenes), projekt.kanal_abdecken(X, "gear", fremdes))
    pd.testing.assert_frame_equal(nb["saliency"](eigenes, X, y), projekt.saliency(fremdes, X, y), atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError):
        nb["rundenprofile"](X[:, :10])


def test_glaetten_lehnt_gerade_fenster_ab(nb):
    _, X, _ = _kleine_cnn_daten()
    with pytest.raises(ValueError):
        nb["glaetten"](X, fenster=4)
    assert nb["glaetten"](X, fenster=5).shape == X.shape


def test_cnn_probelauf_trainiert_eine_epoche():
    pytest.importorskip("torch")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    _, X, y = _kleine_cnn_daten()
    assert nb["CnnKlassifikator"](breite=1, epochen=30, geraet="cpu").fit(X, y).epochen_gelaufen_ == 1


def test_gitter_gleich_wie_im_projekt(nb):
    from sklearn.model_selection import ParameterGrid
    import src.einstellungen_waehlen as projekt
    import scripts.rechne_tuning_cnn as projekt_cnn

    def einstellungen(gitter):
        return sorted(sorted(e.items(), key=lambda p: p[0]).__repr__() for e in ParameterGrid(gitter))

    for name in ("lda", "forest"):
        erstes, nachtrag = projekt.GITTER[name], projekt.GITTER_NACHTRAG[name]
        erwartet = einstellungen((erstes if isinstance(erstes, list) else [erstes])
                                 + (nachtrag if isinstance(nachtrag, list) else [nachtrag]))
        assert einstellungen(nb["GITTER"][name]) == erwartet
    assert set(nb["GITTER"]) == {"lda", "forest"}
    assert nb["GITTER_KONTROLLMODELL"] == projekt.GITTER_KONTROLLMODELL["forest"]
    assert nb["GITTER_CNN"] == projekt_cnn.GITTER_CNN


def _lda_gitter():
    return [{"pca__n_components": [0.5, 0.9], "lineardiscriminantanalysis__solver": ["svd"]},
            {"pca__n_components": [0.9], "lineardiscriminantanalysis__solver": ["lsqr"],
             "lineardiscriminantanalysis__shrinkage": ["auto"]}]


def test_tuning_waehlt_dieselbe_einstellung_wie_im_projekt(nb):
    import src.einstellungen_waehlen as projekt
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=6, fahrersignal=0.4)
    merkmale, fahrer = nb["merkmalsmatrix"](runden), runden["driver"].to_numpy()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    eigene = nb["einstellungen_bewerten"]("lda", merkmale, fahrer, runden, tuning, _lda_gitter(), 1)
    fremde = projekt.einstellungen_bewerten("lda", merkmale, fahrer, runden, tuning, gitter=_lda_gitter())
    assert len(eigene) == len(fremde) == 3
    assert list(eigene.columns[-2:]) == ["accuracy", "top3"] and "seconds" not in eigene
    np.testing.assert_allclose(eigene["accuracy"], fremde["accuracy"])
    np.testing.assert_allclose(eigene["top3"], fremde["top3"])
    erste_fremde = fremde.iloc[0]
    erste = nb["beste_einstellung"](eigene)
    assert erste["pca__n_components"] == erste_fremde["pca__n_components"]
    assert erste["lineardiscriminantanalysis__solver"] == erste_fremde["lineardiscriminantanalysis__solver"]


def test_beste_einstellung_ueberlebt_die_reise_ueber_parquet(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    einstellungen = [{"max_features": "sqrt", "min_samples_leaf": 1, "max_depth": None},
                     {"max_features": 0.05, "min_samples_leaf": 3, "max_depth": 12},
                     {"max_features": 1.0, "min_samples_leaf": 5, "max_depth": None}]

    def beste_mit_gewinner(gewinner):
        genauigkeit = [0.5 if i == gewinner else 0.3 for i in range(3)]
        tabelle = nb["zwischenspeichern"](f"tuning_{gewinner}", lambda: nb["einstellungen_tabelle"](
            einstellungen, [{"accuracy": a, "top3": 0.8} for a in genauigkeit]))
        return nb["beste_einstellung"](pd.read_parquet(tmp_path / f"tuning_{gewinner}.parquet")), tabelle

    for gewinner in range(3):
        beste, _ = beste_mit_gewinner(gewinner)
        assert beste == einstellungen[gewinner]
        assert {k: type(v) for k, v in beste.items()} == {k: type(v) for k, v in einstellungen[gewinner].items()}
    assert type(beste_mit_gewinner(2)[0]["max_features"]) is float            # 1.0 wird nie zu int 1


def test_einstellungen_bewerten_liefert_parquet_faehige_tabelle(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=6, fahrersignal=0.4)
    kontrolle = nb["kontrollmatrix"](runden)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    gitter = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 20]}
    tabelle = nb["zwischenspeichern"]("tuning_kontrolle", lambda: nb["einstellungen_bewerten"](
        "forest", kontrolle, runden["driver"].to_numpy(), runden, tuning, gitter, 1))
    assert len(tabelle) == 6
    beste = nb["beste_einstellung"](pd.read_parquet(tmp_path / "tuning_kontrolle.parquet"))
    assert set(beste) == {"max_features", "min_samples_leaf"}
    assert isinstance(beste["min_samples_leaf"], int) and isinstance(beste["max_features"], (str, float))
    nb["mit_einstellungen"]("forest", beste)                       # sklearn akzeptiert die Werte


def test_beste_einstellung_bei_gleichstand_die_erste_und_lda_ohne_shrinkage(nb):
    tabelle = pd.DataFrame({"pca__n_components": [0.5, 0.9, 0.95], "accuracy": [0.4, 0.4, 0.3], "top3": [0.7] * 3})
    assert nb["beste_einstellung"](tabelle) == {"pca__n_components": 0.5}
    gleichstand = nb["einstellungen_tabelle"]([{"a": 1}, {"a": 2}, {"a": 3}],
                                              [{"accuracy": 0.4, "top3": 0.7}, {"accuracy": 0.4, "top3": 0.7},
                                               {"accuracy": 0.5, "top3": 0.7}])
    assert nb["beste_einstellung"](gleichstand) == {"a": 3} and list(gleichstand["a"]) == [3, 1, 2]
    lda = nb["einstellungen_tabelle"](
        [{"pca__n_components": 0.5, "solver": "lsqr", "shrinkage": "auto"}, {"pca__n_components": 0.9, "solver": "svd"}],
        [{"accuracy": 0.5, "top3": 0.7}, {"accuracy": 0.6, "top3": 0.8}])
    assert nb["beste_einstellung"](lda) == {"pca__n_components": 0.9, "solver": "svd"}
    assert nb["beste_einstellung"](lda.iloc[::-1]) == {"pca__n_components": 0.9, "solver": "svd"}


def test_beste_einstellung_laesst_ganze_zahlen_ganze_zahlen_bei_rein_numerischer_tabelle(nb):
    tabelle = nb["einstellungen_tabelle"]([{"breite": 1, "epochen": 30}, {"breite": 2, "epochen": 60}],
                                          [{"accuracy": 0.8}, {"accuracy": 0.9}])
    beste = nb["beste_einstellung"](tabelle)
    assert beste == {"breite": 2, "epochen": 60} and all(type(v) is int for v in beste.values())


def test_probelauf_bewertet_nur_die_erste_einstellung():
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    from tests.kuenstliche_daten import kuenstliche_runden
    runden = kuenstliche_runden(anzahl_rennen=6, fahrersignal=0.4)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    tabelle = nb["einstellungen_bewerten"]("lda", nb["merkmalsmatrix"](runden), runden["driver"].to_numpy(),
                                           runden, tuning, nb["GITTER"]["lda"], 1)
    assert len(tabelle) == 1


def test_mit_einstellungen_setzt_die_parameter(nb):
    lda = nb["mit_einstellungen"]("lda", {"pca__n_components": 0.9})
    assert lda.get_params()["pca__n_components"] == 0.9
    forest = nb["mit_einstellungen"]("forest", {"max_features": "sqrt", "min_samples_leaf": 5})
    assert forest.get_params()["max_features"] == "sqrt" and forest.get_params()["min_samples_leaf"] == 5
    pytest.importorskip("torch")
    cnn = nb["mit_einstellungen"]("cnn", {"breite": 1, "epochen": 30, "verschiebung": 3})
    assert (cnn.breite, cnn.epochen, cnn.verschiebung) == (1, 30, 3)


def test_cnn_tuning_wie_im_skript_ein_training_auf_allen_nicht_tuning_runden():
    pytest.importorskip("torch")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    runden, _, _ = _kleine_cnn_daten()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    tabelle = nb["einstellungen_bewerten"]("cnn", nb["merkmalsmatrix"](runden), runden["driver"].to_numpy(),
                                           runden, tuning, {"breite": [1], "epochen": [1]}, 1)
    assert list(tabelle.columns) == ["breite", "epochen", "accuracy"] and len(tabelle) == 1
    assert 0 <= tabelle["accuracy"].iloc[0] <= 1


def test_kapitel_4_im_notebook():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    for text in ("## 4. Die drei Modelle", "### 4.1", "### 4.2", "### 4.3", "Kontrollmodell", "kreisförmig",
                 "globale"):
        assert text in markdown
    assert "Abstände unter 1 Punkt gelten als gleichwertig" in "\n".join(z.source for z in zellen)
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    ohne_tag = [z.source for z in zellen if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(4\.\d+)"', quelle)]
    assert nummern == [f"4.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 2
    gesamt = "\n".join(ohne_tag)
    for name in ("tuning_lda", "tuning_forest", "tuning_cnn", "tuning_kontrolle"):
        assert f'zwischenspeichern("{name}"' in gesamt
    assert "beste = " in gesamt and "tuning_tabellen" in gesamt


# ---------------------------------------------------------------- Kapitel 6: Stufe B

def _runden_stufe_b(**einstellungen):
    from tests.kuenstliche_daten import kuenstliche_runden
    standard = dict(anzahl_rennen=12, fahrersignal=1.0, teamsignal=0.5, runden_je_fahrer=12)
    return kuenstliche_runden(**{**standard, **einstellungen})


def test_zufall_team_und_top3(nb):
    klassen = np.array(["A", "B", "C", "D"])
    team_von = {"A": "T1", "B": "T1", "C": "T2", "D": "T2"}
    assert nb["zufall_team"](np.array(["A", "C"]), klassen, team_von) == 0.5
    assert nb["zufall_top3"](klassen) == 0.75
    assert nb["zufall_top3"](np.array(["A", "B"])) == 1.0
    # ein Team mit drei der vier Klassen: Mittel über die Testrunden
    assert nb["zufall_team"](np.array(["A", "D"]), klassen, {"A": "T1", "B": "T1", "C": "T1", "D": "T2"}) == (0.75 + 0.25) / 2
    assert nb["zufall_im_team"](np.array([2, 2, 4])) == (0.5 + 0.5 + 0.25) / 3


@pytest.mark.parametrize("aufteilung", ["loro", "saison", "group10"])
def test_stufe_b_gleich_wie_im_projekt(nb, aufteilung):
    import src.stufe_b as projekt
    from src.modelle import modelle_erzeugen as projekt_modelle
    runden = _runden_stufe_b()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    zusammenfassung, vorhersagen = nb["stufe_b_rechnen"](
        runden, {"lda": nb["modelle_erzeugen"]()["lda"]}, aufteilung, nie_testen=tuning, mindestrunden=10)
    fremd = projekt.stufe_b_rechnen(runden, {"lda": projekt_modelle()["lda"]}, {"saison": "season"}.get(aufteilung, aufteilung),
                                    mindestrunden=10, nie_testen=tuning)["lda"]
    zeile = zusammenfassung.iloc[0]
    assert list(zusammenfassung.columns)[:1] == ["model"]
    for eigen, fremdes in [("accuracy", fremd.genauigkeit), ("team_accuracy", fremd.team_genauigkeit),
                           ("top3", fremd.top3), ("within_team_accuracy", fremd.genauigkeit_im_team),
                           ("chance", fremd.zufall), ("n_classes", fremd.anzahl_fahrer),
                           ("n_skipped", fremd.uebersprungen)]:
        assert zeile[eigen] == pytest.approx(fremdes), eigen
    assert zeile["team_chance"] == pytest.approx(0.5) and zeile["top3_chance"] == 3 / 4
    assert zeile["within_team_chance"] == pytest.approx(0.5)
    assert set(vorhersagen.columns) >= {"race_id", "driver", "team", "pred", "model"}
    assert (vorhersagen["model"] == "lda").all() and len(vorhersagen) == len(fremd.vorhersagen)
    assert not set(vorhersagen["race_id"]) & set(tuning)
    np.testing.assert_array_equal(vorhersagen["pred"], fremd.vorhersagen["pred"])


def test_stufe_b_teamrelativ_kanaele_und_kontrolle_gleich_wie_im_projekt(nb):
    import src.stufe_b as projekt
    from src.aufbereitung import teammittel_abziehen
    from src.modelle import modelle_erzeugen as projekt_modelle
    runden = _runden_stufe_b()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    lda = {"lda": nb["modelle_erzeugen"]()["lda"]}
    eigen, _ = nb["stufe_b_rechnen"](runden, lda, "loro", nie_testen=tuning, teamrelativ=True, mindestrunden=10)
    fremd = projekt.stufe_b_rechnen(teammittel_abziehen(runden).reset_index(drop=True),
                                    {"lda": projekt_modelle()["lda"]}, "loro", nie_testen=tuning, mindestrunden=10)["lda"]
    assert eigen["accuracy"].iloc[0] == pytest.approx(fremd.genauigkeit)
    assert eigen["within_team_accuracy"].iloc[0] == pytest.approx(fremd.genauigkeit_im_team)
    eigen, _ = nb["stufe_b_rechnen"](runden, lda, "group10", nie_testen=tuning, kanaele=("speed", "throttle"),
                                     mindestrunden=10)
    fremd = projekt.stufe_b_rechnen(runden, {"lda": projekt_modelle()["lda"]}, "group10", nie_testen=tuning,
                                    kanaele=("speed", "throttle"), mindestrunden=10)["lda"]
    assert eigen["accuracy"].iloc[0] == pytest.approx(fremd.genauigkeit)
    kontrolle = {"forest": nb["mit_einstellungen"]("forest", {"max_features": 1.0, "min_samples_leaf": 5})}
    eigen, _ = nb["stufe_b_rechnen"](runden, kontrolle, "loro", nie_testen=tuning, merkmalsart="kontrolle",
                                     mindestrunden=10)
    # gewollt anders als im Projekt: Kontrollmatrix nur mit Reifen und Rundennummer (8 Spalten, dort 16 mit Sektorzeiten)
    assert nb["kontrollmatrix"](runden).shape[1] == 8
    from src.bewertung import ueber_aufteilungen_bewerten as projekt_bewertung
    projekt_forest = projekt_modelle()["forest"].set_params(max_features=1.0, min_samples_leaf=5)
    fremd = projekt_bewertung(projekt_forest, nb["kontrollmatrix"](runden), runden["driver"].to_numpy(),
                              list(projekt.aufteilungen_stufe_b(runden, "loro", tuning)))
    assert eigen["accuracy"].iloc[0] == pytest.approx(fremd.genauigkeit)


def test_unbekannter_testfahrer_wird_gezaehlt_und_uebersprungen(nb):
    # Fahrer EEE fährt nur im Rennen 2022-02, ist also in genau diesem Test unbekannt (Review Focus 3)
    runden = _runden_stufe_b(fahrer_je_team={"T1": ("AAA", "BBB", "EEE"), "T2": ("CCC", "DDD")})
    runden = runden[(runden["driver"] != "EEE") | (runden["race_id"] == "2022-02")].reset_index(drop=True)
    rennen_eee = int((runden["driver"] == "EEE").sum())
    assert rennen_eee > 0
    lda = {"lda": nb["modelle_erzeugen"]()["lda"]}
    zusammenfassung, vorhersagen = nb["stufe_b_rechnen"](runden, lda, "loro", mindestrunden=10, mindestsaisons=1)
    zeile = zusammenfassung.iloc[0]
    assert zeile["n_skipped"] == rennen_eee
    assert len(vorhersagen) == len(runden) - rennen_eee and "EEE" not in set(vorhersagen["driver"])
    # EEE ist im Test unbekannt und zählt nicht als Alternative im Team: immer zwei Kandidaten, Zufall 1/2
    assert zeile["within_team_chance"] == pytest.approx(0.5)
    assert 0 <= zeile["within_team_accuracy"] <= 1 and zeile["accuracy"] > 0
    assert set(vorhersagen["pred_in_team"]) <= {"AAA", "BBB", "CCC", "DDD"}
    # die Wahrscheinlichkeiten haben eine Spalte je Klasse; die des unbekannten Fahrers bleibt 0
    fahrer = runden["driver"].to_numpy()
    rennen = runden["race_id"].to_numpy()
    aufteilung = [(np.flatnonzero(rennen != "2022-02"), np.flatnonzero(rennen == "2022-02"))]
    bewertung = nb["ueber_aufteilungen_bewerten"](nb["modelle_erzeugen"]()["lda"], nb["merkmalsmatrix"](runden), fahrer, aufteilung)
    spalte_eee = list(bewertung.klassen).index("EEE")
    assert bewertung.uebersprungen == rennen_eee and bewertung.wahrscheinlichkeiten.shape[1] == len(bewertung.klassen)
    assert (bewertung.wahrscheinlichkeiten[:, spalte_eee] == 0).all()
    np.testing.assert_allclose(bewertung.wahrscheinlichkeiten.sum(axis=1), 1.0)
    np.testing.assert_array_equal(bewertung.vorhergesagte_fahrer,
                                  bewertung.klassen[np.argmax(bewertung.wahrscheinlichkeiten, axis=1)])


def test_zufallsteilung_ist_das_leck_und_testet_nie_ein_tuning_rennen(nb):
    runden = _runden_stufe_b()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    (training, test), = list(nb["aufteilungen_stufe_b"](runden, "zufall", tuning))
    rennen = runden["race_id"].to_numpy()
    assert set(rennen[training]) >= set(rennen[test])               # jedes Testrennen steht auch im Training
    assert not set(rennen[test]) & set(tuning)
    assert not set(training) & set(test)
    assert len(test) == pytest.approx(0.2 * (~np.isin(rennen, tuning)).sum(), abs=1)
    with pytest.raises(AssertionError):
        nb["pruefe_keine_ueberschneidung"](runden, training, test)
    erneut, = list(nb["aufteilungen_stufe_b"](runden, "zufall", tuning))
    np.testing.assert_array_equal(erneut[1], test)                   # fester Startwert


def test_stufe_b_lauf_speichert_beides_und_liest_beim_zweiten_mal(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    runden = _runden_stufe_b()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    lda = nb["modelle_erzeugen"]()["lda"]
    erste = nb["stufe_b_lauf"]("loro", "lda", runden, lda, "loro", nie_testen=tuning, mindestrunden=10)
    assert (tmp_path / "stufe_b_loro_lda.parquet").exists() and (tmp_path / "stufe_b_loro_lda_vorhersagen.parquet").exists()
    assert not list(tmp_path.glob("*.tmp"))
    zusammenfassung, vorhersagen = erste
    assert zusammenfassung["model"].tolist() == ["lda"]
    spalten = ["accuracy", "chance", "team_accuracy", "team_chance", "top3", "top3_chance",
               "within_team_accuracy", "within_team_chance", "n_classes", "n_skipped"]
    assert list(zusammenfassung.columns)[-len(spalten):] == spalten
    assert {"race_id", "driver", "team", "pred", "model"} <= set(vorhersagen.columns)
    # zweiter Aufruf: rechnet nichts, liest (ein Modell, das beim Training abbricht, stört nicht)
    class Kaputt:
        def get_params(self, deep=True): raise AssertionError("darf nicht gerechnet werden")
    zweite = nb["stufe_b_lauf"]("loro", "lda", runden, Kaputt(), "loro", nie_testen=tuning, mindestrunden=10)
    pd.testing.assert_frame_equal(zweite[0], pd.read_parquet(tmp_path / "stufe_b_loro_lda.parquet"))
    pd.testing.assert_frame_equal(zweite[1], pd.read_parquet(tmp_path / "stufe_b_loro_lda_vorhersagen.parquet"))
    pd.testing.assert_frame_equal(zweite[0], zusammenfassung)
    # die Vorhersagen sind fertig, die Zusammenfassung fehlt (Abbruch dazwischen): beides wird sauber nachgeholt
    (tmp_path / "stufe_b_loro_lda.parquet").unlink()
    dritte = nb["stufe_b_lauf"]("loro", "lda", runden, lda, "loro", nie_testen=tuning, mindestrunden=10)
    pd.testing.assert_frame_equal(dritte[0], zusammenfassung)


def test_cnn_in_stufe_b_mit_kanalauswahl_und_ohne_cuda():
    pytest.importorskip("torch")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    runden = _runden_stufe_b(anzahl_rennen=6, runden_je_fahrer=8, fahrersignal=3.0)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    # die nicht gewählten Kanäle sind Null, das Netz sieht nur die gewählten
    null = nb["merkmale_mit_kanaelen"](runden, ("speed", "brake"))
    voll = nb["merkmalsmatrix"](runden)
    assert null.shape == voll.shape
    r = nb["RASTERPUNKTE"]
    np.testing.assert_array_equal(null[:, :r], voll[:, :r])
    np.testing.assert_array_equal(null[:, 2 * r:3 * r], voll[:, 2 * r:3 * r])
    assert (null[:, r:2 * r] == 0).all() and (null[:, 3 * r:] == 0).all()
    cnn = {"cnn": nb["CnnKlassifikator"](breite=1, epochen=1, geraet="cpu", stapelgroesse=16)}
    zusammenfassung, vorhersagen = nb["stufe_b_rechnen"](runden, cnn, "group10", nie_testen=tuning,
                                                         kanaele=("speed",), mindestrunden=10)
    assert zusammenfassung["model"].tolist() == ["cnn"] and len(vorhersagen) > 0
    assert 0 <= zusammenfassung["accuracy"].iloc[0] <= 1


def test_kapitel_6_im_notebook():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    for text in ("## 6. Stufe B", "### 6.1", "### 6.2", "### 6.3", "### 6.4", "### 6.5", "### 6.6", "### 6.7",
                 "Leakage", "Kontrollmodell"):
        assert text in markdown
    gesamt_quelle = "\n".join(z.source for z in zellen)
    # die beiden Aussagen aus der Review dürfen nicht absolut im Text stehen
    assert "stärkstes Fahrersignal" not in gesamt_quelle
    assert "Eine Runde verrät den Fahrer" not in gesamt_quelle
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    ohne_tag = [z.source for z in zellen if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(6\.\d+)"', quelle)]
    assert nummern == [f"6.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 5
    gesamt = "\n".join(ohne_tag)
    for kennung in ("zufall", "loro", "saison", "teamrelativ", "ablation"):
        assert kennung in gesamt
    assert "stufe_b_modelle(" in gesamt and "vorhersagen_b_loro" in gesamt and "ergebnis_b" in gesamt
    assert "zufall_team(" in gesamt and "zufall_top3(" in gesamt


def test_prozesse_fuer_cnn_ohne_gpu_ein_prozess(monkeypatch):
    pytest.importorskip("torch")
    import torch
    nb = funktionen_laden()
    cnn, lda = nb["CnnKlassifikator"](), nb["modelle_erzeugen"]()["lda"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert nb["prozesse_fuer"](cnn) == 1 and nb["prozesse_fuer"](lda) == nb["PROZESSE"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert nb["prozesse_fuer"](cnn) == nb["GPU_PROZESSE"]
    assert nb["prozent"](0.449) == "44,9 %" and nb["punkte"](0.05) == "+5,0 Punkte" and nb["punkte"](-0.123) == "-12,3 Punkte"


def test_teamrelatives_tuning_gleich_wie_im_projekt(nb):
    import src.einstellungen_waehlen as projekt
    from src.aufbereitung import teamrelative_merkmale as projekt_teamrelativ
    runden = _runden_stufe_b()
    fahrer = nb["geeignete_fahrer"](runden, 10)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    relativ = nb["teamrelative_merkmale"](runden, fahrer)
    fremd_relativ = projekt_teamrelativ(runden, fahrer)
    np.testing.assert_allclose(nb["merkmalsmatrix"](relativ), nb["merkmalsmatrix"](fremd_relativ))
    gitter = {"max_features": ["sqrt", 0.1], "min_samples_leaf": [3, 5]}
    eigene = nb["einstellungen_bewerten"]("forest", nb["merkmalsmatrix"](relativ), relativ["driver"].to_numpy(), relativ, tuning, gitter, 1)
    fremde = projekt.einstellungen_bewerten("forest", nb["merkmalsmatrix"](fremd_relativ), fremd_relativ["driver"].to_numpy(),
                                            fremd_relativ, tuning, gitter=gitter)
    assert len(eigene) == len(fremde) == 4
    np.testing.assert_allclose(eigene["accuracy"], fremde["accuracy"])
    assert nb["beste_einstellung"](eigene)["min_samples_leaf"] == fremde.iloc[0]["min_samples_leaf"]


def test_ergebnis_ergaenzen_ist_idempotent(nb):
    alt = pd.DataFrame({"teilung": ["loro", "saison"], "model": ["lda", "lda"], "accuracy": [0.1, 0.2]})
    neu = pd.DataFrame({"teilung": ["saison"], "model": ["lda"], "accuracy": [0.5]})
    einmal = nb["ergebnis_ergaenzen"](alt, neu)
    zweimal = nb["ergebnis_ergaenzen"](einmal, neu)
    pd.testing.assert_frame_equal(einmal, zweimal)
    assert len(einmal) == 2 and einmal.set_index("teilung").loc["saison", "accuracy"] == 0.5


def test_kapitel_6_teamrelativ_getunt_und_ohne_unbelegte_aussagen():
    gesamt = "\n".join(z.source for z in _zellen())
    for name in ("tuning_teamrel_", "modelle_teamrelativ", "ergebnis_ergaenzen("):
        assert name in gesamt
    for text in ("nicht neu getunt", "fast immer größer", "wirkt das Leck am stärksten", "Ein Teil des Gelernten ist das Auto",
                 "split()[0].replace"):
        assert text not in gesamt


# ---------------------------------------------------------------- Kapitel 5: Stufe A

def _runden_stufe_a(**einstellungen):
    from tests.kuenstliche_daten import kuenstliche_runden
    standard = dict(anzahl_rennen=6, fahrersignal=1.0, teamsignal=0.0, runden_je_fahrer=20)
    return kuenstliche_runden(**{**standard, **einstellungen})


def _schnelle_modelle(modelle):
    modelle["forest"].set_params(n_estimators=20)
    return {name: modelle[name] for name in ("lda", "forest")}


@pytest.mark.parametrize("modus", ["same_race_halves", "loro"])
def test_stufe_a_gleich_wie_im_projekt(nb, modus):
    from src.modelle import modelle_erzeugen as projekt_modelle
    from src.stufe_a import stufe_a_rechnen as projekt_rechnen, stufe_a_zusammenfassen as projekt_zusammen
    runden = _runden_stufe_a()
    eigene = nb["stufe_a_rechnen"](runden, _schnelle_modelle(nb["modelle_erzeugen"]()), modus, nie_testen=["2022-01"])
    fremde = projekt_rechnen(runden, _schnelle_modelle(projekt_modelle()), modus, nie_testen=["2022-01"])
    assert len(eigene) == len(fremde) > 0 and set(eigene["model"]) == {"lda", "forest"}
    assert "2022-01" not in set(eigene["race_id"])
    assert list(eigene.columns) == list(fremde.columns)
    for spalte in ("race_id", "year", "team", "driver_a", "driver_b", "model", "n_test", "status"):
        assert eigene[spalte].tolist() == fremde[spalte].tolist(), spalte
    np.testing.assert_allclose(eigene["accuracy"], fremde["accuracy"])
    np.testing.assert_allclose(eigene["auc"], fremde["auc"])
    pd.testing.assert_frame_equal(nb["stufe_a_zusammenfassen"](eigene, modus), projekt_zusammen(fremde, modus))


def test_stufe_a_nur_testen_und_zu_wenige_gemeinsame_rennen(nb):
    from src.modelle import modelle_erzeugen as projekt_modelle
    from src.stufe_a import stufe_a_rechnen as projekt_rechnen
    runden = _runden_stufe_a()
    runden = runden[~((runden["driver"] == "BBB") & (runden["year"] == 2023))]      # T1 hat 2023 nur einen Fahrer
    modelle = {"lda": nb["modelle_erzeugen"]()["lda"]}
    eigene = nb["stufe_a_rechnen"](runden, modelle, "loro", nur_testen=["2022-02", "2022-03"])
    fremde = projekt_rechnen(runden, {"lda": projekt_modelle()["lda"]}, "loro", nur_testen=["2022-02", "2022-03"])
    assert set(eigene["race_id"]) == {"2022-02", "2022-03"}
    np.testing.assert_allclose(eigene["accuracy"], fremde["accuracy"])
    assert nb["teamkollegen_paare"](runden) == __import__("src.stufe_a", fromlist=["x"]).teamkollegen_paare(runden)


def test_stufe_a_parallel_gibt_dieselbe_tabelle(nb):
    runden = _runden_stufe_a()
    modelle = {"lda": nb["modelle_erzeugen"]()["lda"]}
    pd.testing.assert_frame_equal(nb["stufe_a_rechnen"](runden, modelle, "loro", prozesse=1),
                                  nb["stufe_a_rechnen"](runden, modelle, "loro", prozesse=2))


def test_stufe_a_gitter_gleich_wie_im_projekt(nb):
    from sklearn.model_selection import ParameterGrid
    import src.einstellungen_waehlen as projekt

    def einstellungen(gitter):
        return sorted(repr(sorted(e.items())) for e in ParameterGrid(gitter))

    def liste(gitter):
        return gitter if isinstance(gitter, list) else [gitter]

    for modus in ("same_race_halves", "loro"):
        for name in ("lda", "forest"):
            erwartet = liste(projekt.gitter_stufe_a(name, modus)) + liste(
                projekt.GITTER_STUFE_A_NACHTRAG[modus].get(name, []))
            assert einstellungen(nb["gitter_stufe_a"](name, modus)) == einstellungen(erwartet), (name, modus)
    assert nb["KENNZAHL_STUFE_A"] == "mean_acc"


def test_stufe_a_tuning_gleich_wie_im_projekt(nb, tmp_path):
    import src.einstellungen_waehlen as projekt
    runden = _runden_stufe_a(fahrersignal=0.4)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    haupt = [{"pca__n_components": [0.5, 0.9], "lineardiscriminantanalysis__solver": ["svd"]}]
    nachtrag = [{"pca__n_components": [0.3], "lineardiscriminantanalysis__solver": ["svd"]},
                {"pca__n_components": [0.3], "lineardiscriminantanalysis__solver": ["lsqr"],
                 "lineardiscriminantanalysis__shrinkage": ["auto"]}]
    for modus in ("same_race_halves", "loro"):
        eigene = nb["einstellungen_bewerten_stufe_a"]("lda", runden, tuning, modus, gitter=haupt, nachtrag=nachtrag)
        fremd_haupt = projekt.einstellungen_bewerten_stufe_a("lda", runden, tuning, modus, gitter=haupt)
        fremd_nachtrag = projekt.einstellungen_bewerten_stufe_a("lda", runden, tuning, modus, gitter=nachtrag)
        fremd_haupt.to_csv(tmp_path / f"tuning_stage_a_{modus}_lda.csv", index=False)
        fremd_nachtrag.to_csv(tmp_path / f"tuning_stage_a_{modus}_lda_ext.csv", index=False)
        assert len(eigene) == len(fremd_haupt) + len(fremd_nachtrag) == 4
        assert {"mean_acc", "mean_auc", "n_duels"} <= set(eigene.columns) and "seconds" not in eigene
        np.testing.assert_allclose(sorted(eigene["mean_acc"]),
                                   sorted(np.concatenate([fremd_haupt["mean_acc"], fremd_nachtrag["mean_acc"]])))
        assert eigene["mean_acc"].is_monotonic_decreasing
        erwartet = projekt.beste_einstellung("lda", tmp_path, "tuning_stage_a_" + modus + "_", kennzahl="mean_acc")
        gewaehlt = nb["beste_einstellung"](eigene, kennzahl=nb["KENNZAHL_STUFE_A"])
        assert gewaehlt == {k: v for k, v in erwartet.items()}, modus
        assert "mean_acc" not in gewaehlt and "n_duels" not in gewaehlt


def test_stufe_a_tuning_forest_typen_ueber_parquet_und_zwischenspeicher(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    runden = _runden_stufe_a(fahrersignal=0.4)
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    gitter = {"max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 3]}
    aufrufe = []
    erste = nb["stufe_a_tuning"]("loro", "forest", runden, tuning, gitter=gitter, nachtrag=[], prozesse=1)
    assert (tmp_path / "tuning_stufe_a_loro_forest.parquet").exists() and len(erste) == 4
    zweite = nb["stufe_a_tuning"]("loro", "forest", runden.iloc[:0], tuning, gitter=gitter, nachtrag=[], prozesse=1)
    pd.testing.assert_frame_equal(erste, zweite)                  # gelesen, nicht neu gerechnet
    beste = nb["beste_einstellung"](zweite, kennzahl="mean_acc")
    assert set(beste) == {"max_features", "min_samples_leaf"}
    assert isinstance(beste["min_samples_leaf"], int) and beste["max_features"] in ("sqrt", 0.2)
    nb["mit_einstellungen"]("forest", beste)                      # lässt sich als Modell setzen


def test_stufe_a_modus_speichert_unter_dem_namen_aus_r4(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    runden = _runden_stufe_a()
    modell = nb["modelle_erzeugen"]()["lda"]
    tabelle = nb["stufe_a_modell"]("same_race_halves", "lda", modell, runden, nie_testen=["2022-01"], prozesse=1)
    assert (tmp_path / "stufe_a_same_race_halves_lda.parquet").exists()
    gelesen = pd.read_parquet(tmp_path / "stufe_a_same_race_halves_lda.parquet")
    pd.testing.assert_frame_equal(gelesen, tabelle)
    assert set(tabelle["model"]) == {"lda"} and tabelle["status"].eq("ok").all()


def test_cnn_in_stufe_a_laeuft_auf_der_cpu_im_probelauf():
    pytest.importorskip("torch")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    runden = _runden_stufe_a(fahrersignal=3.0, runden_je_fahrer=40)
    cnn = {"cnn": nb["CnnKlassifikator"](breite=1, epochen=1, geraet="cpu", stapelgroesse=16)}
    tabelle = nb["stufe_a_rechnen"](runden, cnn, "same_race_halves", nur_testen=["2022-01"], mindestrunden=40)
    assert set(tabelle["model"]) == {"cnn"} and len(tabelle) == 2 and tabelle["status"].eq("ok").all()


@pytest.mark.filterwarnings("ignore:A worker stopped while some jobs:UserWarning")      # loky beendet seine Worker nach dem Test
def test_cnn_in_stufe_a_mit_mehreren_prozessen(monkeypatch):
    """Mehrprozess-Pfad des CNN: die im Notebook definierte Klasse wird per Wert in die loky-Worker gepickelt."""
    pytest.importorskip("torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    nb = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    runden = _runden_stufe_a(fahrersignal=3.0, runden_je_fahrer=40)
    cnn = {"cnn": nb["CnnKlassifikator"](breite=1, epochen=1, geraet="cpu", stapelgroesse=16)}
    parallel = nb["stufe_a_rechnen"](runden, cnn, "same_race_halves", nur_testen=["2022-01", "2022-02"], mindestrunden=40, prozesse=2)
    seriell = nb["stufe_a_rechnen"](runden, cnn, "same_race_halves", nur_testen=["2022-01", "2022-02"], mindestrunden=40, prozesse=1)
    assert len(parallel) == 4 and parallel["status"].eq("ok").all()
    assert parallel["race_id"].tolist() == seriell["race_id"].tolist()
    np.testing.assert_allclose(parallel["accuracy"], seriell["accuracy"], atol=1e-6)


def test_trainingsrunden_je_duell_und_optimiererschritte(nb):
    runden = _runden_stufe_a()
    halbe = nb["trainingsrunden_je_duell"](runden, "same_race_halves")
    loro = nb["trainingsrunden_je_duell"](runden, "loro")
    assert len(halbe) == len(loro) == 12 and (halbe == 20).all()      # 2 Fahrer x 20 Runden, halbiert
    assert (loro > halbe).all()
    assert nb["optimiererschritte"](20, epochen=30, stapelgroesse=256) == 30
    assert nb["optimiererschritte"](700, epochen=30, stapelgroesse=256) == 90


def test_reifen_gegenprobe_gruppiert_nach_mischung_und_alter(nb):
    runden = _runden_stufe_a()
    tabelle = nb["stufe_a_rechnen"](runden, {"lda": nb["modelle_erzeugen"]()["lda"]}, "same_race_halves")
    reifen = nb["reifen_gegenprobe"](runden, tabelle)
    assert {"model", "gleiche Mischung", "Altersunterschied", "accuracy"} <= set(reifen.columns)
    assert set(reifen["model"]) == {"lda"} and 0 < len(reifen) <= len(tabelle)
    zusammen = nb["reifen_zusammenfassen"](reifen)
    assert {"model", "Gruppe", "Genauigkeit", "Duelle"} <= set(zusammen.columns)
    assert zusammen["Duelle"].sum() >= len(reifen)


def test_kapitel_5_im_notebook():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    alles = "\n".join(z.source for z in zellen)
    for text in ("## 5. Stufe A", "### 5.1", "### 5.2", "### 5.3", "### 5.4", "### 5.5", "### 5.6"):
        assert text in markdown, text
    for text in ("Obergrenze", "nicht unabhängig", "nicht verschachtelt", "Optimiererschritte", "tuning_stufe_a_"):
        assert text in alles, text
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    ohne_tag = [z.source for z in zellen if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(5\.\d+)"', quelle)]
    assert nummern == [f"5.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 3
    gesamt = "\n".join(ohne_tag)
    for name in ("stufe_a_modell(", "stufe_a_tuning(", "ergebnis_a", "reifen_gegenprobe(", "KENNZAHL_STUFE_A", "beste[\"cnn\"]"):
        assert name in gesamt, name
    # Kapitel 5 steht vor Kapitel 6, und was es aus Kapitel 6 braucht, ist vor ihm definiert
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith(("## 5.", "## 6."))]
    assert len(kopf) == 2 and zellen[kopf[0]].source.startswith("## 5.")
    vor_kapitel_5 = "\n".join(z.source for z in zellen[:kopf[0]] if z.cell_type == "code")
    for name in ("def prozesse_fuer", "def prozent", "def punkte", "def stufe_a_rechnen", "def beste_einstellung"):
        assert name in vor_kapitel_5, name
    zwischen = "\n".join(z.source for z in zellen[kopf[0]:kopf[1]]
                         if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", []))
    for name in ("stufe_b_modelle", "stufe_b_lauf", "genauigkeit_balken", "ergebnis_b", "vorhersagen_b_loro", "modelle_b"):
        assert name not in zwischen, name
    # keine Zahl im Text ohne Rechnung: Verweise auf Ergebnisse stehen nur in f-Strings
    assert "643" not in markdown and "650" not in markdown


def test_reifen_urteil_falsche_richtung_ist_kein_hinweis(nb):
    # verschiedene Mischung deutlich SCHWERER als gleiche (Abstand -10 Punkte, kleine Streuung): kein Reifeneffekt
    erwartet_hoeher, vergleich = np.full(100, 0.80), np.full(100, 0.90)
    erwartet_hoeher[::2] += 0.01
    erwartet_hoeher[1::2] -= 0.01
    assert nb["reifen_urteil"](erwartet_hoeher, vergleich)["urteil"] == "kein Hinweis"


def test_reifen_urteil_grosser_abstand_mit_grosser_streuung_ist_nicht_entscheidbar(nb):
    erwartet_hoeher = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.6, 1.0, 0.5, 1.0, 0.5, 1.0, 0.6])
    vergleich = np.array([0.5, 0.9, 0.5, 0.9, 0.5, 0.9, 0.5, 0.8, 0.5, 0.9, 0.5, 0.7])
    ergebnis = nb["reifen_urteil"](erwartet_hoeher, vergleich)
    assert ergebnis["abstand"] >= nb["SCHWELLE_REIFEN"]
    assert ergebnis["urteil"] == "nicht entscheidbar"


def test_reifen_urteil_grosser_abstand_mit_kleiner_streuung_ist_hinweis(nb):
    erwartet_hoeher = np.array([0.95, 0.93] * 50)
    vergleich = np.array([0.85, 0.87] * 50)
    ergebnis = nb["reifen_urteil"](erwartet_hoeher, vergleich)
    assert ergebnis["urteil"] == "Hinweis" and ergebnis["untere"] > 0


def test_reifen_urteil_kleiner_abstand_kleine_streuung_ist_kein_hinweis(nb):
    erwartet_hoeher, vergleich = np.array([0.90, 0.91] * 50), np.array([0.90, 0.89] * 50)
    assert nb["reifen_urteil"](erwartet_hoeher, vergleich)["urteil"] == "kein Hinweis"


def test_reifen_urteil_zu_wenige_duelle_ist_nicht_entscheidbar(nb):
    assert nb["reifen_urteil"](np.array([0.9]), np.array([0.5, 0.6]))["urteil"] == "nicht entscheidbar"


def test_reifen_gesamturteil(nb):
    gesamt = nb["reifen_gesamturteil"]
    assert gesamt([]) == "zu wenige Duelle"
    assert gesamt(["kein Hinweis", "kein Hinweis"]) == "kein Hinweis"
    assert gesamt(["kein Hinweis", "nicht entscheidbar"]) == "nicht entscheidbar"
    assert gesamt(["nicht entscheidbar", "Hinweis"]) == "Hinweis"


def test_kapitel_5_gitteraussage_ist_belegt_und_keine_warnfilter_global():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    assert "kleiner und anders geschnitten" not in markdown
    gitterzelle = [z.source for z in zellen if z.cell_type == "code" and "gitter_stufe_a(name, modus)" in z.source
                   and "display(pd.DataFrame(gitter_zeilen))" in z.source]
    assert len(gitterzelle) == 1 and "anzahl(GITTER[" in gitterzelle[0] and "Markdown(" in gitterzelle[0]
    # kein globaler Warnfilter: jede Filterung steht in einem catch_warnings-Block (sonst verschwinden auch
    # die Warnungen in allen späteren Kapiteln)
    for zelle in zellen:
        if zelle.cell_type == "code" and re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source):
            erste = re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source).start()
            assert "catch_warnings()" in zelle.source[:erste], zelle.source[:80]


# ---------------------------------------------------------------- Kapitel 7: Stufe C

def _runden_stufe_c(**einstellungen):
    from tests.kuenstliche_daten import kuenstliche_runden
    standard = dict(anzahl_rennen=6, fahrersignal=1.0, teamsignal=0.5, runden_je_fahrer=12, wechsel={"AAA": ("T2", 3)})
    return kuenstliche_runden(**{**standard, **einstellungen})


def test_wechsel_gleich_wie_im_projekt(nb):
    import src.stufe_c as projekt
    runden = _runden_stufe_c(wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)})
    eigen = nb["teamwechsel_finden"](runden, mindestrunden=10)
    pd.testing.assert_frame_equal(eigen, projekt.teamwechsel_finden(runden, mindestrunden=10))
    assert eigen["driver"].tolist() == ["AAA", "CCC"]


def test_stufe_c_als_er_selbst_gleich_wie_im_projekt(nb):
    import src.stufe_c as projekt
    runden = _runden_stufe_c()
    tuning = nb["tuning_rennen_waehlen"](runden, je_jahr=1)
    eigen = nb["stufe_c_rechnen"](runden, "lda", mindestrunden=10, nie_testen=tuning,
                                  modell=nb["modelle_erzeugen"]()["lda"], rennen_gruppen=2)
    fremd = projekt.stufe_c_rechnen(runden, "lda", mindestrunden=10, nie_testen=tuning,
                                    modell=nb["modelle_erzeugen"]()["lda"], rennen_gruppen=2)
    assert len(eigen) == len(fremd) == 1
    for spalte in ("driver", "old_team", "new_team", "first_new_race", "model", "n_new_laps", "share_as_driver",
                   "share_as_old_team_mate", "chance", "n_classes", "race_folds", "new_team_drivers",
                   "old_team_mates", "top_preds", "pred_counts"):
        assert eigen[spalte].iloc[0] == pytest.approx(fremd[spalte].iloc[0]), spalte
    # die alte Zuordnung (irgendein Fahrer des neuen Teams) bleibt als eigene Spalte erhalten
    assert eigen["share_as_new_team_driver_alt"].iloc[0] == pytest.approx(fremd["share_as_new_team_driver"].iloc[0])
    assert eigen["share_other_alt"].iloc[0] == pytest.approx(fremd["share_other"].iloc[0])
    assert eigen["share_as_new_team_driver"].iloc[0] <= eigen["share_as_new_team_driver_alt"].iloc[0] + 1e-12
    zeile = eigen.iloc[0]
    assert (zeile["share_as_driver"] + zeile["share_as_new_team_driver"] + zeile["share_as_old_team_mate"]
            + zeile["share_other"]) == pytest.approx(1.0)
    assert (zeile["share_new_team_other_race"]
            == pytest.approx(zeile["share_as_new_team_driver_alt"] - zeile["share_as_new_team_driver"]))


def test_neuer_teamkollege_nur_aus_demselben_rennen(nb):
    # künstlich: im neuen Team T2 fährt in Rennen 1 BBB, in Rennen 2 CCC neben dem Wechsler AAA.
    zeilen = [("2022-01", "T1", "AAA"), ("2022-01", "T1", "DDD"),
              ("2023-01", "T2", "AAA"), ("2023-01", "T2", "BBB"),
              ("2023-02", "T2", "AAA"), ("2023-02", "T2", "CCC")]
    runden = pd.DataFrame(zeilen, columns=["race_id", "team", "driver"])
    wechsel = pd.DataFrame([dict(driver="AAA", old_team="T1", new_team="T2", first_new_race="2023-01")]).itertuples().__next__()
    testzeilen = np.array([2, 4])                      # AAA in Rennen 1 und Rennen 2
    # CCC in Rennen 1 ist kein neuer Teamkollege, in Rennen 2 schon
    zeile = nb["_wechsel_zusammenfassen"](runden, wechsel, "lda", testzeilen, np.array(["CCC", "CCC"]), 0.1, 10, 5)
    assert zeile["share_as_new_team_driver"] == 0.5
    assert zeile["share_as_new_team_driver_alt"] == 1.0         # alte Zuordnung: irgendein Fahrer des neuen Teams
    assert zeile["share_new_team_other_race"] == 0.5
    assert zeile["share_other"] == 0.5 and zeile["share_other_alt"] == 0.0
    beide = nb["_wechsel_zusammenfassen"](runden, wechsel, "lda", testzeilen, np.array(["BBB", "CCC"]), 0.1, 10, 5)
    assert beide["share_as_new_team_driver"] == 1.0 and beide["share_other"] == 0.0
    assert beide["share_as_driver"] == 0.0 and beide["share_as_old_team_mate"] == 0.0
    alter = nb["_wechsel_zusammenfassen"](runden, wechsel, "lda", testzeilen, np.array(["DDD", "AAA"]), 0.1, 10, 5)
    assert alter["share_as_old_team_mate"] == 0.5 and alter["share_as_driver"] == 0.5


def test_wechsler_ohne_testrennen_wird_uebersprungen_statt_abzustuerzen(nb):
    runden = _runden_stufe_c()
    alle_neuen = sorted(set(runden.loc[(runden["driver"] == "AAA") & (runden["team"] == "T2"), "race_id"]))
    ergebnis = nb["stufe_c_rechnen"](runden, "lda", mindestrunden=10, nie_testen=alle_neuen,
                                     modell=nb["modelle_erzeugen"]()["lda"])
    assert ergebnis.empty and "share_as_driver" in ergebnis.columns


def test_probelauf_testrennen_je_wechsel_nur_das_erste_ohne_tuning(nb):
    runden = _runden_stufe_c(wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)})
    nie_testen = nb["probelauf_nie_testen"](runden, ["2023-01"], mindestrunden=10)
    testbar = sorted(set(runden["race_id"]) - set(nie_testen))
    # AAA (ab 2023-01, ein Tuning-Rennen) bekommt 2023-02, CCC (ab 2023-02) ebenfalls
    assert testbar == ["2023-02"]


def test_rest_aufteilen_gleich_wie_im_projekt(nb, monkeypatch):
    import src.auswertung as projekt
    import src.stufe_c as projekt_c
    for ziel in (nb["MOTORLIEFERANT"], projekt.MOTORLIEFERANT):
        monkeypatch.setitem(ziel, "T1", "Ferrari")
        monkeypatch.setitem(ziel, "T2", "Honda/RBPT")
        monkeypatch.setitem(ziel, "T3", "Ferrari")
    runden = _runden_stufe_c(fahrer_je_team={"T1": ("AAA", "BBB"), "T2": ("CCC", "DDD"), "T3": ("EEE", "FFF")},
                            runden_je_fahrer=30)
    modell = nb["modelle_erzeugen"]()["lda"]
    eigen = nb["stufe_c_rechnen"](runden, "lda", mindestrunden=10, modell=modell, rennen_gruppen=2)
    fremd = projekt_c.stufe_c_rechnen(runden, "lda", mindestrunden=10, modell=nb["modelle_erzeugen"]()["lda"], rennen_gruppen=2)
    eigen = eigen.assign(label="AAA: T1 → T2")
    fremd = fremd.assign(label="AAA: T1 → T2")
    namen = {"lda": "LDA"}
    meins = nb["rest_aufteilen"](next(eigen.itertuples()), runden, namen)
    seins = projekt.rest_aufteilen(next(fremd.itertuples()), runden, namen)
    for schluessel in ("Modell", "Wechsel", "Lieferant", "frühere Fahrer des neuen Teams", "gleicher Motorlieferant",
                       "übrige Fahrer", "erwartet frühere", "erwartet Lieferant", "frühere", "Lieferant-Fahrer"):
        assert meins[schluessel] == pytest.approx(seins[schluessel]) if isinstance(seins[schluessel], float) else meins[schluessel] == seins[schluessel], schluessel
    # neues Team je Rennen plus neues Team in anderen Rennen ergibt die alte Zuordnung
    assert (meins["neues Team (Testrennen)"] + meins["neues Team, anderes Rennen"]
            == pytest.approx(seins["neues Team (Testrennen)"]))
    assert meins["Auto insgesamt"] == pytest.approx(seins["neues Team (Testrennen)"] + seins["frühere Fahrer des neuen Teams"]
                                                    + seins["gleicher Motorlieferant"])
    assert nb["haupt_team"](runden).equals(projekt.haupt_team(runden))


def test_stufe_c_lauf_speichert_unter_dem_namen_aus_r4_und_liest_dann(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    runden = _runden_stufe_c()
    modell = nb["modelle_erzeugen"]()["lda"]
    erste = nb["stufe_c_lauf"]("lda", runden, modell, mindestrunden=10)
    assert (tmp_path / "stufe_c_lda.parquet").exists() and not list(tmp_path.glob("*.tmp"))

    class Verboten:
        def get_params(self, deep=True):
            raise AssertionError("darf nicht gerechnet werden")

    zweite = nb["stufe_c_lauf"]("lda", runden, Verboten(), mindestrunden=10)
    pd.testing.assert_frame_equal(erste, zweite)
    assert zweite["share_as_driver"].dtype == float and zweite["driver"].tolist() == ["AAA"]


def test_alt_gegen_neu_nimmt_die_vorhersagen_im_alten_team_aus_stufe_b(nb):
    ergebnis = pd.DataFrame([dict(driver="AAA", old_team="T1", new_team="T2", model="lda", share_as_driver=0.25,
                                  n_classes=20),
                             dict(driver="XXX", old_team="T1", new_team="T2", model="lda", share_as_driver=0.5,
                                  n_classes=20)])
    vorhersagen_b = pd.DataFrame({
        "driver": ["AAA"] * 4 + ["BBB"], "team": ["T1"] * 3 + ["T2", "T1"], "pred": ["AAA", "AAA", "BBB", "AAA", "BBB"],
        "model": ["lda"] * 5})
    tabelle = nb["alt_gegen_neu"](vorhersagen_b, ergebnis)
    assert tabelle["Testrunden alt"].tolist() == [3, 0]
    assert tabelle["alt"].iloc[0] == pytest.approx(2 / 3) and np.isnan(tabelle["alt"].iloc[1])
    assert tabelle["neu"].tolist() == [0.25, 0.5]


def test_kapitel_7_im_notebook():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    alles = "\n".join(z.source for z in zellen)
    for text in ("## 7. Stufe C", "### 7.1", "### 7.2", "### 7.3", "### 7.4", "### 7.5", "### 7.6", "### 7.7",
                 "neuer Teamkollege", "Motorlieferant"):
        assert text in markdown, text
    # Placebo-Gegenprobe gehört nicht ins Notebook, ebenso nicht die Variante mit denselben Rennen im Training
    assert "samerace" not in alles and "Placebo" not in alles
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 7.")]
    assert len(kopf) == 1
    kapitel = zellen[kopf[0]:]
    ohne_tag = [z.source for z in kapitel if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(7\.\d+)"', quelle)]
    assert nummern == [f"7.{i}" for i in range(1, len(nummern) + 1)] and len(nummern) >= 3
    gesamt = "\n".join(ohne_tag)
    for name in ("stufe_c_lauf(", "vorhersagen_b_loro", "rest_aufteilen(", "modelle_b", "tuning_rennen", "beste[\"cnn\"]",
                 "alt_gegen_neu(", "share_as_new_team_driver_alt"):
        assert name in gesamt, name
    # die Funktionen stehen in Zellen mit Tag vor Kapitel 7
    funktionen = "\n".join(z.source for z in zellen[:kopf[0]] if z.cell_type == "code" and "funktionen" in z.metadata.get("tags", []))
    for name in ("def teamwechsel_finden", "def stufe_c_rechnen", "def _aufteilungen_eines_wechsels",
                 "def _wechsel_zusammenfassen", "def haupt_team", "def rest_aufteilen", "def stufe_c_lauf"):
        assert name in funktionen, name
    # Zahlen im Text kommen aus Code: Kennzahlen aus dem Altnotebook stehen nicht im Markdown
    for zahl in ("56 %", "49 bis 61", "7 bis 15", "34 bis 39"):
        assert zahl not in markdown, zahl
    # Warnungen nie global unterdrücken
    for zelle in kapitel:
        if zelle.cell_type == "code" and re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source):
            erste = re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source).start()
            assert "catch_warnings()" in zelle.source[:erste]


def test_stufe_c_lauf_ohne_wechsler_im_test_speichert_leere_tabelle_lesbar(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    runden = _runden_stufe_c()
    alle_neuen = sorted(set(runden.loc[(runden["driver"] == "AAA") & (runden["team"] == "T2"), "race_id"]))
    modell = nb["modelle_erzeugen"]()["lda"]
    erste = nb["stufe_c_lauf"]("lda", runden, modell, mindestrunden=10, nie_testen=alle_neuen)
    zweite = nb["stufe_c_lauf"]("lda", runden, modell, mindestrunden=10, nie_testen=alle_neuen)
    assert erste.empty and zweite.empty and "share_as_driver" in zweite.columns


# ---------------------------------------------------------------- Kapitel 7, Fix-Runde 1

def test_probelauf_rechnet_hoechstens_drei_wechsel_voll_lauf_alle(nb):
    probe = funktionen_laden({"ABGABE_PROBELAUF": "1"})
    assert probe["HOECHSTENS_WECHSEL_C"] == 3
    assert nb["HOECHSTENS_WECHSEL_C"] is None


def test_stufe_c_rechnen_begrenzt_die_zahl_der_wechsel(nb):
    runden = _runden_stufe_c(wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)})
    modell = nb["modelle_erzeugen"]()["lda"]
    alle = nb["stufe_c_rechnen"](runden, "lda", mindestrunden=10, modell=modell)
    erster = nb["stufe_c_rechnen"](runden, "lda", mindestrunden=10, modell=modell, hoechstens_wechsel=1)
    assert alle["driver"].tolist() == ["AAA", "CCC"] and erster["driver"].tolist() == ["AAA"]
    pd.testing.assert_frame_equal(erster, alle.iloc[:1])


def test_probelauf_nie_testen_beachtet_die_begrenzung(nb):
    runden = _runden_stufe_c(wechsel={"AAA": ("T2", 3), "CCC": ("T1", 4)})
    nie_testen = nb["probelauf_nie_testen"](runden, [], mindestrunden=10, hoechstens_wechsel=1)
    assert sorted(set(runden["race_id"]) - set(nie_testen)) == ["2023-01"]


def test_kapitel_7_aussagen_aus_zahlen_statt_fest():
    zellen = _zellen()
    alles = "\n".join(z.source for z in zellen)
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    assert "erklären den Abfall vermutlich nicht allein" not in alles
    assert "ändern sich dabei nicht" not in alles
    assert "senkt den Anteil" not in alles
    assert "Lieferanten 2022 bis 2025: Mercedes" not in markdown
    # die unbelegte Vermutung „nach Runden gewichtet läge die Erwartung höher“ ist gestrichen (Abschluss-Review)
    assert "vermutlich etwas höher" not in alles and "Gewichtung nach Trainingsrunden statt nach Fahrern ist nicht gerechnet" in alles
    assert "for lieferant in" in alles or "MOTORLIEFERANT.items()" in alles


# ---------------------------------------------------------------- Kapitel 8: Woran erkannt wird

def _runden_kapitel_8(**einstellungen):
    from tests.kuenstliche_daten import kuenstliche_runden
    standard = dict(anzahl_rennen=6, fahrersignal=1.0, teamsignal=0.5, runden_je_fahrer=8)
    return kuenstliche_runden(**{**standard, **einstellungen})


def test_wichtigkeit_je_abschnitt_gleich_wie_im_projekt(nb):
    import src.interpretation as projekt
    wichtigkeiten = np.random.default_rng(0).random(1605)
    pd.testing.assert_frame_equal(nb["wichtigkeit_je_abschnitt"](wichtigkeiten), projekt.wichtigkeit_je_abschnitt(wichtigkeiten))


def test_lda_projektion_gleich_wie_im_projekt(nb):
    import src.interpretation as projekt
    runden = _runden_kapitel_8(fahrersignal=2.0)
    merkmale, fahrer = nb["merkmalsmatrix"](runden), runden["driver"].to_numpy()
    eigen, anteile = nb["lda_projektion"](merkmale, fahrer)
    fremd, fremde_anteile = projekt.lda_projektion(merkmale, fahrer)
    np.testing.assert_allclose(eigen, fremd, atol=1e-10)
    np.testing.assert_allclose(anteile, fremde_anteile, atol=1e-12)


def test_streuung_nach_ebene_gleich_wie_im_projekt(nb):
    import src.interpretation as projekt
    runden = _runden_kapitel_8()
    spalten = ["speed_000", "throttle_100", "thr_mean", "brk_mean"]
    eigen = nb["streuung_nach_ebene"](runden, spalten)
    pd.testing.assert_frame_equal(eigen, projekt.streuung_nach_ebene(runden, spalten))
    np.testing.assert_allclose(eigen[["team", "driver", "lap"]].sum(axis=1), 1.0)


def test_hat_team_gewechselt_gleich_wie_im_projekt(nb):
    import src.stufe_c as projekt
    runden = _runden_kapitel_8(wechsel={"AAA": ("T2", 3)})
    test = runden[runden["year"] == 2023]
    vorher = runden[runden["year"] < 2023]
    np.testing.assert_array_equal(nb["hat_team_gewechselt"](test, vorher, 2023), projekt.hat_team_gewechselt(test, vorher, 2023))
    assert nb["hat_team_gewechselt"](test, vorher, 2023).any()


class _Stellvertreter:
    """Ein Modell mit festen Wahrscheinlichkeiten, nur für die Wahl im Team."""

    def __init__(self, klassen, wahrscheinlichkeiten):
        self.classes_ = np.array(klassen)
        self._wahrscheinlichkeiten = np.array(wahrscheinlichkeiten, dtype=float)

    def predict_proba(self, X):
        return self._wahrscheinlichkeiten


def test_wahl_im_team_nur_mit_bekannten_kollegen(nb):
    modell = _Stellvertreter(["AAA", "CCC"], [[0.6, 0.4], [0.2, 0.8]])
    wahr = np.array(["AAA", "AAA"])
    kollegen = [["AAA", "BBB"], ["AAA", "CCC"]]       # BBB kennt das Modell nicht
    vorhergesagt, im_team, anzahl = nb["_vorhersagen_im_team"](modell, None, wahr, kollegen)
    assert vorhergesagt.tolist() == ["AAA", "CCC"]
    assert im_team[0] is None and anzahl[0] == 1       # nur ein bekannter Fahrer im Team: keine Wahl
    assert im_team[1] == "CCC" and anzahl[1] == 2
    zeile = nb["_pruefung_zeile"]("loro", "basis", wahr, vorhergesagt, im_team, anzahl)
    assert zeile["n_in_team"] == 1 and zeile["accuracy_in_team"] == 0.0
    assert zeile["chance_in_team"] == 0.5 and zeile["n_test"] == 2


def test_wahl_im_team_zaehlt_nicht_wenn_der_wahre_fahrer_unbekannt_ist(nb):
    modell = _Stellvertreter(["BBB", "CCC"], [[0.6, 0.4]])
    _, im_team, anzahl = nb["_vorhersagen_im_team"](modell, None, np.array(["AAA"]), [["AAA", "BBB", "CCC"]])
    assert im_team[0] is None and anzahl[0] == 2


def test_cnn_pruefungen_zeilen_und_gruppen(nb):
    runden = _runden_kapitel_8(fahrersignal=3.0, wechsel={"AAA": ("T2", 3)})
    einstellungen = dict(breite=1, epochen=1, verschiebung=3, geraet="cpu")
    tuning = ["2022-01", "2023-01"]
    tabelle = nb["cnn_pruefungen"](runden, tuning, einstellungen, saisontest_jahre=(2023,))
    assert list(tabelle.columns[:5]) == ["check", "variant", "accuracy", "accuracy_in_team", "n_test"]
    loro = tabelle[tabelle["check"] == "loro"].set_index("variant")
    assert list(loro.index) == ["basis", "geglaettet", "ohne_speed", "ohne_throttle", "ohne_brake", "ohne_gear"]
    nicht_tuning = runden[~runden["race_id"].isin(tuning)]
    assert (loro["n_test"] == len(nicht_tuning)).all()          # Tuning-Rennen sind nie Testrennen
    assert loro["accuracy"].between(0, 1).all() and (loro["chance"] == 0.25).all()
    saison = tabelle[tabelle["check"] == "season_switch"].set_index("variant")
    assert list(saison.index) == ["basis_same_team", "basis_new_team"]
    test_2023 = nicht_tuning[nicht_tuning["year"] == 2023]
    assert saison["n_test"].sum() == len(test_2023)
    assert saison.loc["basis_new_team", "n_test"] == int(((test_2023["driver"] == "AAA") & (test_2023["team"] == "T2")).sum())
    nb["cnn_pruefungen"](runden, tuning, einstellungen, saisontest_jahre=(2023,)).pipe(
        lambda zweite: pd.testing.assert_frame_equal(zweite, tabelle))      # gleicher Startwert, gleiche Zahlen


def test_cnn_pruefungen_ohne_wechsler_hat_keine_neue_team_zeile_und_laesst_sich_speichern(nb, tmp_path):
    runden = _runden_kapitel_8(fahrersignal=3.0)
    tabelle = nb["cnn_pruefungen"](runden, ["2022-01"], dict(breite=1, epochen=1, verschiebung=3, geraet="cpu"),
                                   saisontest_jahre=(2023, 2025))
    saison = tabelle[tabelle["check"] == "season_switch"]
    assert saison["variant"].tolist() == ["basis_same_team"]     # 2025 gibt es nicht, kein Wechsler: keine Zeilen für leere Gruppen
    tabelle.to_parquet(tmp_path / "x.parquet")                    # parquet-fähig (R2)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "x.parquet"), tabelle)


def test_saliency_rechnen_hat_vier_kanaele_und_400_punkte(nb):
    runden = _runden_kapitel_8(fahrersignal=3.0)
    tabelle = nb["saliency_rechnen"](runden, ["2023-02"], dict(breite=1, epochen=1, verschiebung=3, geraet="cpu"))
    assert list(tabelle.columns) == ["point", "speed", "throttle", "brake", "gear"] and len(tabelle) == 400
    assert (tabelle[["speed", "throttle", "brake", "gear"]].to_numpy() >= 0).all()


def test_wichtigkeit_rechnen_drei_ziele_summieren_zu_eins(nb):
    runden = _runden_kapitel_8(fahrersignal=2.0, teamsignal=1.0)
    relativ = nb["teamrelative_merkmale"](runden, ["AAA", "BBB", "CCC", "DDD"])
    tabelle = nb["wichtigkeit_rechnen"](runden, relativ, {"max_features": 0.05, "min_samples_leaf": 3}, baeume=10)
    assert list(tabelle.columns) == ["channel", "position", "importance_driver", "importance_team", "importance_teamrel"]
    assert len(tabelle) == 1605
    np.testing.assert_allclose(tabelle[["importance_driver", "importance_team", "importance_teamrel"]].sum().to_numpy(), 1.0)


def test_anteil_durch_gruppen(nb):
    achsen = pd.DataFrame({"z1": [0.0, 0.0, 5.0, 5.0], "z2": [1.0, 1.0, -3.0, -3.0]}, index=list("abcd"))
    anteil, zufall = nb["anteil_durch_gruppen"](achsen, pd.Series(["x", "x", "y", "y"], index=achsen.index))
    assert anteil == pytest.approx(1.0) and 0.0 < zufall < 0.8


def test_streuung_zusammenfassen_hat_kennzahlen_und_kanaele(nb):
    tabelle = nb["streuung_zusammenfassen"](_runden_kapitel_8())
    assert tabelle["name"].tolist() == list(nb["KENNZAHLEN"]) + list(nb["KANAELE"])
    assert tabelle["art"].tolist() == ["Kennzahl"] * 5 + ["Kanal"] * 4
    np.testing.assert_allclose(tabelle[["team", "driver", "lap"]].sum(axis=1), 1.0)


def test_kapitel_8_im_notebook():
    import re
    zellen = _zellen()
    markdown = "\n".join(z.source for z in zellen if z.cell_type == "markdown")
    for text in ("## 8. Woran erkannt wird", "### 8.1", "### 8.2", "### 8.3", "### 8.4", "### 8.5", "### 8.6", "### 8.7",
                 "Verschiebungsinvarianz", "Gradient × Eingabe", "lokale Erklärung", "Verteilungsverschiebung"):
        assert text in markdown, text
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 8.")]
    assert len(kopf) == 1
    kapitel = zellen[kopf[0]:]
    ohne_tag = [z.source for z in kapitel if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", [])]
    nummern = [n for quelle in ohne_tag for n in re.findall(r'abbildung_zeigen\(\w+, "(8\.\d+)"', quelle)]
    assert nummern == [f"8.{i}" for i in range(1, len(nummern) + 1)] and 4 <= len(nummern) <= 6
    gesamt = "\n".join(ohne_tag)
    for name in ("zwischenspeichern(\"interpretation_wichtigkeit\"", "zwischenspeichern(\"interpretation_streuung\"",
                 "zwischenspeichern(\"interpretation_lda\"", "zwischenspeichern(\"interpretation_saliency\"",
                 "zwischenspeichern(\"cnn_pruefungen\"", "beste[\"forest\"]", "beste[\"cnn\"]",
                 "MOTORLIEFERANT"):
        assert name in gesamt, name
    funktionen = "\n".join(z.source for z in zellen[:kopf[0]] if z.cell_type == "code" and "funktionen" in z.metadata.get("tags", []))
    for name in ("def wichtigkeit_je_abschnitt", "def lda_projektion", "def streuung_nach_ebene", "def cnn_pruefungen",
                 "def saliency_rechnen", "def wichtigkeit_rechnen", "def hat_team_gewechselt", "def _vorhersagen_im_team"):
        assert name in funktionen, name
    code = [z.source for z in zellen if z.cell_type == "code"]
    assert not any(re.search(r"^\s*(from|import) src\b", quelle, re.M) for quelle in code)
    for zelle in kapitel:
        if zelle.cell_type == "code" and re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source):
            erste = re.search(r"\b(filterwarnings|simplefilter)\(", zelle.source).start()
            assert "catch_warnings()" in zelle.source[:erste]
    # Zahlen im Text kommen aus Code: Kennzahlen aus dem Altnotebook stehen nicht im Markdown
    for zahl in ("37 bis 41 %", "72 %", "89 %", "38 %", "16 %"):
        assert zahl not in markdown, zahl


def test_kapitel_8_formulierungen_aus_zahlen_statt_fest():
    zellen = _zellen()
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 8.")][0]
    kapitel = "\n".join(z.source for z in zellen[kopf:])
    assert "Verhältnis der Wichtigkeit ist bei" in kapitel and "am größten" in kapitel
    assert "relativ am wenigsten vom Auto" not in kapitel
    assert "am ehesten Fahrer" not in kapitel and "Die Bremse ist am ehesten" not in kapitel
    assert "was das Netz nutzt" in kapitel          # Abfall misst nicht nur das, was das Netz nutzt
    assert "Vermutung" in kapitel


def _zwischenfazit_8(nb, verlust_glaetten, saliency_verteilt, alle_unter_1, einseitig=False):
    from IPython.display import Markdown
    zelle = [z for z in _zellen() if z.cell_type == "code" and "kanal_groesster_anteil_fahrer" in z.source][-1].source
    ausgabe = []
    kanaele = list(nb["KANAELE"])
    namen = [nb["KANALNAMEN"][k] for k in kanaele]
    je_kanal = pd.DataFrame({"Fahrer": [0.25] * 4, "Team": [0.25] * 4}, index=namen)
    verhaeltnis = pd.Series([1.0, 0.9, 0.8, 0.7], index=namen)
    abdeck = pd.DataFrame({"accuracy": [0.2, 0.3, 0.3, 0.3]}, index=[f"ohne_{k}" for k in kanaele])
    raum = dict(nb, display=lambda objekt: ausgabe.append(objekt.data), Markdown=Markdown, kanalzeilen=namen, je_kanal=je_kanal,
                groesster_anteil={"Fahrer": namen[0], "Team": namen[0]}, auto_am_wenigsten=namen[0], auto_am_meisten=namen[3],
                verhaeltnis_kanal=verhaeltnis, verhaeltnis_je_merkmal=pd.Series([0.2, 0.5] if alle_unter_1 else [0.2, 1.5]),
                abstand_zum_team=0.5, abstand_zum_feld=1.0, anteil_lieferant=0.7, anteil_zufall=0.3,
                basis_cnn=pd.Series({"accuracy": 0.3, "chance": 0.05}),
                loro_cnn=pd.DataFrame({"accuracy": [0.3 - verlust_glaetten]}, index=["geglaettet"]),
                schlimmster_kanal="Geschwindigkeit", abdeck_zeilen=abdeck, verlust_glaetten=verlust_glaetten,
                verlust_abdecken=0.3 - abdeck["accuracy"], saison_zeilen={}, reihenfolge_saliency=kanaele,
                saliency_anteile=pd.Series([0.4, 0.3, 0.2, 0.1], index=kanaele), saliency_verteilt=saliency_verteilt)
    exec(compile(zelle, "<zwischenfazit>", "exec"), raum)
    return "\n".join(ausgabe)


def test_zwischenfazit_8_richtung_und_bedingungen_folgen_den_zahlen(nb):
    steigt = _zwischenfazit_8(nb, verlust_glaetten=-0.03, saliency_verteilt=False, alle_unter_1=False)
    assert "fällt die Erkennung beim Glätten" not in steigt and "geglättet bei" in steigt
    assert "konzentriert sich auf einzelne Teile" in steigt and "verteilt sich über die Runde" not in steigt
    assert "Nicht alle Merkmale" in steigt and "passt zu einem starken Anteil des Autos" not in steigt
    faellt = _zwischenfazit_8(nb, verlust_glaetten=0.2, saliency_verteilt=True, alle_unter_1=True)
    assert "fällt die Erkennung beim Glätten" in faellt and "verteilt sich über die Runde" in faellt
    assert "passt zu einem starken Anteil des Autos, gemessen wird er so nicht" in faellt
    assert "ist Auto" not in faellt and "ist Auto" not in steigt


# ---------------------------------------------------------------- Kapitel 9: Übersicht und Urteil

_MODELLE_9 = ("lda", "forest", "cnn")
_NAMEN_9 = {"lda": "LDA", "forest": "Random Forest", "cnn": "1D-CNN", "kontrolle": "Kontrollmodell"}


def _tabellen_9(fahrer=0.40, team=0.70, im_team=0.80, relativ=0.10, selbst=0.10, kollege=0.40, mit_c=True, mit_relativ=True, stufe_a=0.75):
    """Künstliche Ergebnisse im Format der Kapitel 5 bis 7 (je Modell dieselben Werte)."""
    zeilen = []
    for modell in _MODELLE_9 + ("kontrolle",):
        zeilen.append(dict(teilung="loro", model=modell, accuracy=fahrer, chance=0.05, team_accuracy=team, team_chance=0.10,
                           top3=0.6, top3_chance=0.15, within_team_accuracy=im_team, within_team_chance=0.5))
        zeilen.append(dict(teilung="saison", model=modell, accuracy=fahrer - 0.05, chance=0.06, team_accuracy=team, team_chance=0.10,
                           top3=0.5, top3_chance=0.15, within_team_accuracy=im_team, within_team_chance=0.5))
        if mit_relativ:
            zeilen.append(dict(teilung="teamrelativ", model=modell, accuracy=relativ, chance=0.05, team_accuracy=0.2, team_chance=0.10,
                               top3=0.2, top3_chance=0.15, within_team_accuracy=0.6, within_team_chance=0.5))
    ergebnis_b = pd.DataFrame(zeilen)
    wert_a = pd.DataFrame({"mean_acc": [stufe_a] * 6}, index=pd.MultiIndex.from_product([["same_race_halves", "loro"], _MODELLE_9],
                                                                                    names=["mode", "model"]))
    mittel_c = (pd.DataFrame({"share_as_driver": selbst, "share_as_new_team_driver": kollege, "chance": 0.06}, index=list(_MODELLE_9))
                if mit_c else pd.DataFrame(columns=["share_as_driver", "share_as_new_team_driver", "chance"]))
    return ergebnis_b, wert_a, mittel_c


def test_uebersicht_hat_alle_stufen_modelle_und_zufall(nb):
    ergebnis_b, wert_a, mittel_c = _tabellen_9()
    tabelle = nb["uebersicht_bauen"](ergebnis_b, wert_a, mittel_c, _MODELLE_9)
    assert list(tabelle.columns) == ["Stufe", "Maß", "Zufall", "lda", "forest", "cnn", "kontrolle"]
    zeile = lambda stufe, mass: tabelle[(tabelle["Stufe"] == stufe) & (tabelle["Maß"] == mass)].iloc[0]
    assert zeile("A", "Rennhälfte")["lda"] == 0.75 and zeile("A", "Rennhälfte")["Zufall"] == pytest.approx(0.5)
    assert zeile("A", "Leave-one-race-out")["cnn"] == 0.75
    assert zeile("B", "Fahrer, Leave-one-race-out")["forest"] == pytest.approx(0.40) and zeile("B", "Fahrer, Leave-one-race-out")["Zufall"] == pytest.approx(0.05)
    assert zeile("B", "Team, Leave-one-race-out")["Zufall"] == pytest.approx(0.10)
    assert zeile("B", "Wahl im Team, Leave-one-race-out")["lda"] == 0.80
    assert zeile("B", "Fahrer, Saison-Split 2025")["lda"] == pytest.approx(0.35)
    assert zeile("B", "Fahrer, teamrelativ")["cnn"] == 0.10
    assert zeile("C", "als er selbst im neuen Team")["lda"] == 0.10 and zeile("C", "als er selbst im neuen Team")["Zufall"] == pytest.approx(0.06)
    assert zeile("C", "als neuer Teamkollege")["forest"] == 0.40
    # Das Kontrollmodell gibt es nur in Stufe B; sonst bleibt die Zelle leer
    assert zeile("B", "Fahrer, Leave-one-race-out")["kontrolle"] == 0.40
    assert pd.isna(zeile("A", "Rennhälfte")["kontrolle"]) and pd.isna(zeile("C", "als neuer Teamkollege")["kontrolle"])


def test_uebersicht_ohne_stufe_c_und_ohne_teamrelativ_laesst_zeilen_weg(nb):
    ergebnis_b, wert_a, mittel_c = _tabellen_9(mit_c=False, mit_relativ=False)
    tabelle = nb["uebersicht_bauen"](ergebnis_b, wert_a, mittel_c, _MODELLE_9)
    assert "C" not in set(tabelle["Stufe"])
    assert "Fahrer, teamrelativ" not in set(tabelle["Maß"])


def _belege_9(**werte):
    ergebnis_b, wert_a, mittel_c = _tabellen_9(**werte)
    return {beleg["name"]: beleg for beleg in
            funktionen_laden()["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9)}


def test_belege_auto_wenn_zahlen_es_zeigen():
    belege = _belege_9()      # Teamrelativ 10 % statt 40 %, neues Team 10 %, Kollege vorn, viele Fehler im richtigen Team
    assert belege["Fehler im richtigen Team"]["gilt"] is True
    assert belege["Teamrelativ fällt"]["gilt"] is True
    assert belege["Im neuen Team fällt"]["gilt"] is True
    assert belege["Neuer Teamkollege vorn"]["gilt"] is True
    assert belege["Fahrer unter allen über Zufall"]["gilt"] is True and belege["Wahl im Team über Zufall"]["gilt"] is True
    assert all(trifft for trifft, _ in belege["Teamrelativ fällt"]["je_modell"].values())
    assert "LDA" in belege["Teamrelativ fällt"]["je_modell"]["lda"][1]


def test_belege_gegenzweig_wenn_zahlen_es_nicht_zeigen():
    belege = _belege_9(fahrer=0.40, team=0.41, relativ=0.39, selbst=0.38, kollege=0.01)
    assert belege["Teamrelativ fällt"]["gilt"] is False
    assert belege["Im neuen Team fällt"]["gilt"] is False
    assert belege["Neuer Teamkollege vorn"]["gilt"] is False
    assert belege["Fehler im richtigen Team"]["gilt"] is False       # (0,41-0,40)/(1-0,40) liegt unter dem Erwarteten


def test_belege_ohne_daten_sind_nicht_pruefbar():
    belege = _belege_9(mit_c=False, mit_relativ=False)
    assert belege["Teamrelativ fällt"]["gilt"] is None
    assert belege["Im neuen Team fällt"]["gilt"] is None and belege["Neuer Teamkollege vorn"]["gilt"] is None
    assert belege["Fehler im richtigen Team"]["gilt"] is True


def test_beleg_gilt_nur_bei_mehrheit_der_modelle(nb):
    ergebnis_b, wert_a, mittel_c = _tabellen_9()
    mittel_c.loc["cnn", ["share_as_driver"]] = 0.39       # nur das CNN fällt nicht ab: 2 von 3 genügen
    beleg = {b["name"]: b for b in nb["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9)}["Im neuen Team fällt"]
    assert beleg["gilt"] is True and beleg["je_modell"]["cnn"][0] is False
    mittel_c.loc["forest", ["share_as_driver"]] = 0.39
    beleg = {b["name"]: b for b in nb["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9)}["Im neuen Team fällt"]
    assert beleg["gilt"] is False


def _urteil(nb, **werte):
    ergebnis_b, wert_a, mittel_c = _tabellen_9(**werte)
    return nb["fazit_urteil"](nb["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9))


def test_urteil_beides_aber_vor_allem_das_auto_nur_wenn_belege_es_tragen(nb):
    assert _urteil(nb)["antwort"] == "beides, aber vor allem das Auto"
    # Nur Stufe B spricht fürs Auto (Stufe C fehlt): zwei prüfbare Belege, beide treffen
    assert _urteil(nb, mit_c=False)["antwort"] == "beides, aber vor allem das Auto"


def test_urteil_gegentexte(nb):
    teils = _urteil(nb, relativ=0.39, kollege=0.01)        # Fehler im Team trifft, Stufe C und teamrelativ nicht
    assert teils["antwort"] == "beides, aber das Auto ist nur teilweise belegt"
    assert "vor allem das Auto" not in teils["satz"].replace("„vor allem das Auto“", "")
    kein_auto = _urteil(nb, team=0.41, relativ=0.39, selbst=0.38, kollege=0.01)
    assert kein_auto["antwort"] == "vor allem der Fahrer"
    kein_fahrer = _urteil(nb, fahrer=0.12, im_team=0.5, team=0.5, stufe_a=0.5, relativ=0.0, selbst=0.0)       # Fahrer 0/3, Auto 4/4
    assert kein_fahrer["antwort"] == "vor allem das Auto, der Fahrer ist kaum erkennbar"
    eingeschraenkt = _urteil(nb, fahrer=0.12, im_team=0.5, team=0.5, relativ=0.0, selbst=0.0)       # Fahrer 1/3 (Stufe A trifft noch), Auto 4/4
    assert eingeschraenkt["antwort"] == "vor allem das Auto, der Fahrer ist nur eingeschränkt erkennbar"
    nichts = _urteil(nb, fahrer=0.06, im_team=0.5, team=0.07, relativ=0.06, selbst=0.06, kollege=0.01)
    assert nichts["antwort"] == "keine klare Antwort"


def _belege_kuenstlich(fahrer_gilt, auto_gilt):
    belege = [{"name": f"f{i}", "gruppe": "fahrer", "regel": "", "je_modell": {}, "gilt": g} for i, g in enumerate(fahrer_gilt)]
    return belege + [{"name": f"a{i}", "gruppe": "auto", "regel": "", "je_modell": {}, "gilt": g} for i, g in enumerate(auto_gilt)]


def test_vor_allem_das_auto_in_jeder_variante_nur_mit_genug_auto_belegen(nb):
    # Ein einziger geltender Auto-Beleg von vier trägt „vor allem das Auto“ nicht, auch wenn der Fahrer eingeschränkt erkennbar ist
    schwach = nb["fazit_urteil"](_belege_kuenstlich([True, True, False], [True, False, False, False]))
    assert "vor allem das Auto" not in schwach["antwort"] and "teilweise" in schwach["antwort"]
    kein_fahrer_schwach = nb["fazit_urteil"](_belege_kuenstlich([False, False, False], [True, False, False, False]))
    assert "vor allem das Auto" not in kein_fahrer_schwach["antwort"]
    stark = nb["fazit_urteil"](_belege_kuenstlich([True, True, False], [True, True, True, False]))
    assert stark["antwort"] == "vor allem das Auto, der Fahrer ist nur eingeschränkt erkennbar"
    stark_ohne_fahrer = nb["fazit_urteil"](_belege_kuenstlich([False, False, False], [True, True, True, False]))
    assert stark_ohne_fahrer["antwort"] == "vor allem das Auto, der Fahrer ist kaum erkennbar"


def test_kapitel_9_texte_nennen_keine_festen_parameterwerte():
    import re
    zellen = _zellen()
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 9.")][0]
    markdown = "\n".join(z.source for z in zellen[kopf:] if z.cell_type == "markdown")
    code = "\n".join(z.source for z in zellen[kopf:] if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", []))
    # Schwellen, Merkmalszahl, Baumzahl, Modellzahl und Belegzahl kommen aus dem Code, nicht fest aus der Prosa
    for fest in ("10 Punkte", "Dreifache", "1,5-Fache", "1605", "300 Bäume", "sieben Belege", "drei für den Fahrer"):
        assert fest not in markdown, fest
    assert "jedes der drei Modelle" not in code and "len(loro_9)" in code


def test_kapitel_9_im_notebook():
    import re
    zellen = _zellen()
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 9.")]
    assert len(kopf) == 1
    kapitel = zellen[kopf[0]:]
    markdown = "\n".join(z.source for z in kapitel if z.cell_type == "markdown")
    for text in ("### 9.1", "### 9.2", "### 9.3", "### 9.4", "Tuning", "verschachtelt", "Rennmittel", "teamrelativ", "nicht unabhängig",
                 "Diskriminanzanalyse", "Bagging", "Kreuzvalidierung", "PCA", "Faltung"):
        assert text in markdown + "\n".join(z.source for z in kapitel if z.cell_type == "code"), text
    code = "\n".join(z.source for z in kapitel if z.cell_type == "code" and "funktionen" not in z.metadata.get("tags", []))
    for name in ("uebersicht_bauen(", "fazit_belege(", "fazit_urteil(", "wechselzahl_c", "abbildung_zeigen(abbildung, \"9.1\""):
        assert name in code, name
    funktionen = "\n".join(z.source for z in zellen[:kopf[0] + 20] if z.cell_type == "code" and "funktionen" in z.metadata.get("tags", []))
    for name in ("def uebersicht_bauen", "def fazit_belege", "def fazit_urteil"):
        assert name in funktionen, name
    # Zahlen stehen nicht fest im Markdown (keine Prozentwerte, keine feste Wechselzahl)
    assert not re.search(r"\d+(,\d+)? ?%", markdown)
    assert "neun Wechsel" not in markdown + code and "9 Wechsel" not in markdown + code
    assert not any(re.search(r"^\s*(from|import) src\b", z.source, re.M) for z in kapitel if z.cell_type == "code")


def test_kapitel_8_restpunkte_formulierung():
    zellen = _zellen()
    kopf = [i for i, z in enumerate(zellen) if z.cell_type == "markdown" and z.source.startswith("## 8.")][0]
    kapitel = "\n".join(z.source for z in zellen[kopf:kopf + 40])
    assert "Das Netz stützt sich auf den groben Verlauf" not in kapitel
    assert "bei so wenigen Runden gilt er nicht als Unterschied" not in kapitel


# --- Task 10: Abgleich gegen die bisherigen Ergebnisse (scripts/abgabe_abgleich.py) ---
import math
import pandas as pd
import pytest
from scripts import abgabe_abgleich
from scripts.abgabe_abgleich import ALT, abgleich
SPALTEN = ["groesse", "modell", "soll", "ist", "differenz", "toleranz", "ok"]
B_LORO = "Stufe B LORO Fahrer"


def _stufe_b(accuracy: float) -> pd.DataFrame:
    return pd.DataFrame([{"model": "lda", "split": "loro", "accuracy": accuracy, "team_accuracy": 0.5, "top3": 0.7, "chance": 0.04}])


def _zeile(tabelle: pd.DataFrame, groesse: str, modell: str) -> pd.Series:
    zeilen = tabelle[(tabelle.groesse == groesse) & (tabelle.modell == modell)]
    assert len(zeilen) == 1
    return zeilen.iloc[0]


def test_abgleich_markiert_abweichung(tmp_path):
    alt, neu = tmp_path / "alt", tmp_path / "neu"
    alt.mkdir(), neu.mkdir()
    _stufe_b(0.4485).to_csv(alt / "stage_b_loro_lda.csv", index=False)
    _stufe_b(0.4490).to_parquet(neu / "stufe_b_loro_lda.parquet")          # 0,05 Punkte daneben: passt
    _stufe_b(0.4485).to_csv(alt / "stage_b_loro_forest.csv", index=False)
    _stufe_b(0.4700).to_parquet(neu / "stufe_b_loro_forest.parquet")       # 2 Punkte daneben: Abweichung
    tabelle = abgleich(neu, alt)
    assert list(tabelle.columns) == SPALTEN
    lda = _zeile(tabelle, B_LORO, "lda")
    assert lda.soll == pytest.approx(44.85) and lda.ist == pytest.approx(44.90) and lda.toleranz == 0.1 and lda.ok is True
    forest = _zeile(tabelle, B_LORO, "forest")
    assert forest.differenz == pytest.approx(2.15) and forest.ok is False


def test_fehlende_datei_ist_nicht_ok_und_kein_absturz(tmp_path):
    tabelle = abgleich(tmp_path / "neu", tmp_path / "alt")
    assert len(tabelle) == 27 + 18                      # Prüftabelle + Fallzahlen
    assert tabelle.ist.isna().all()
    geprueft = tabelle[tabelle.ok != abgabe_abgleich.GEWOLLT]
    assert (geprueft.ok == False).all()  # noqa: E712


def test_cnn_toleranz_und_stufe_c_neues_team_nicht_geprueft(tmp_path):
    tabelle = abgleich(tmp_path / "neu", tmp_path / "alt")
    punkte = tabelle[~tabelle.groesse.str.contains("Fallzahl")]
    assert set(punkte[punkte.modell == "cnn"].toleranz) == {1.5}
    assert set(punkte[punkte.modell != "cnn"].toleranz) == {0.1}
    assert set(tabelle[tabelle.groesse.str.contains("Fallzahl")].toleranz) == {0.0}
    neues_team = tabelle[tabelle.groesse == "Stufe C neues Team"]
    assert len(neues_team) == 3 and (neues_team.ok == abgabe_abgleich.GEWOLLT).all()


def test_stufe_a_und_c_mittelwerte(tmp_path):
    alt, neu = tmp_path / "alt", tmp_path / "neu"
    alt.mkdir(), neu.mkdir()
    duelle = pd.DataFrame({"model": ["lda"] * 3, "accuracy": [0.5, 0.7, math.nan], "status": ["ok", "ok", "zu wenige gemeinsame Rennen"]})
    duelle.to_csv(alt / "stage_a_loro.csv", index=False)
    duelle.assign(accuracy=[0.5, 0.7, math.nan]).to_parquet(neu / "stufe_a_loro_lda.parquet")
    c = pd.DataFrame({"share_as_driver": [0.1, 0.3], "share_as_new_team_driver": [0.2, 0.4]})
    c.to_csv(alt / "stage_c_lda.csv", index=False)
    c.to_parquet(neu / "stufe_c_lda.parquet")
    tabelle = abgleich(neu, alt)
    assert _zeile(tabelle, "Stufe A LORO, Mittel der Duelle", "lda").soll == pytest.approx(60.0)
    assert _zeile(tabelle, "Stufe A LORO, Mittel der Duelle", "lda").ok is True
    assert _zeile(tabelle, "Stufe C als er selbst", "lda").ist == pytest.approx(20.0)
    assert _zeile(tabelle, "Stufe C neues Team", "lda").ist == pytest.approx(30.0)


def test_exit_code(tmp_path, capsys):
    assert abgabe_abgleich.main(tmp_path / "neu", tmp_path / "alt") == 1
    assert "Stufe B LORO Fahrer" in capsys.readouterr().out


@pytest.mark.skipif(not (ALT / "stage_b_loro_lda.csv").exists(), reason="alte Ergebnisse fehlen")
def test_soll_entspricht_der_prueftabelle_der_spec(tmp_path):
    spec = {
        ("Stufe A LORO, Mittel der Duelle", "lda"): 62.4, ("Stufe A LORO, Mittel der Duelle", "forest"): 67.6, ("Stufe A LORO, Mittel der Duelle", "cnn"): 90.4,
        ("Stufe A Rennhälfte, Mittel der Duelle", "lda"): 87.4, ("Stufe A Rennhälfte, Mittel der Duelle", "forest"): 90.8, ("Stufe A Rennhälfte, Mittel der Duelle", "cnn"): 87.7,
        ("Stufe B LORO Fahrer", "lda"): 44.9, ("Stufe B LORO Team", "lda"): 59.4, ("Stufe B LORO Top-3", "lda"): 72.1,
        ("Stufe B LORO Fahrer", "forest"): 45.7, ("Stufe B LORO Team", "forest"): 63.8, ("Stufe B LORO Top-3", "forest"): 70.9,
        ("Stufe B LORO Fahrer", "cnn"): 89.3, ("Stufe B LORO Team", "cnn"): 95.6, ("Stufe B LORO Top-3", "cnn"): 98.4,
        ("Stufe B Saison-Split", "lda"): 34.7, ("Stufe B Saison-Split", "forest"): 33.2, ("Stufe B Saison-Split", "cnn"): 60.0,
        ("Stufe B LORO teamrelativ", "lda"): 17.1, ("Stufe B LORO teamrelativ", "forest"): 25.4, ("Stufe B LORO teamrelativ", "cnn"): 84.1,
        ("Stufe C als er selbst", "lda"): 15.0, ("Stufe C neues Team", "lda"): 21.0,
        ("Stufe C als er selbst", "forest"): 7.0, ("Stufe C neues Team", "forest"): 29.8,
        ("Stufe C als er selbst", "cnn"): 13.6, ("Stufe C neues Team", "cnn"): 35.8,
    }
    tabelle = abgleich(tmp_path / "neu")
    assert len(tabelle) == len(spec) + 18
    for (groesse, modell), wert in spec.items():
        assert round(_zeile(tabelle, groesse, modell).soll, 1) == wert, (groesse, modell)


@pytest.mark.skipif(not (ALT / "stage_b_loro_lda.csv").exists(), reason="alte Ergebnisse fehlen")
def test_fallzahlen_soll_entspricht_den_alten_csv(tmp_path):
    tabelle = abgleich(tmp_path / "neu")
    for m in ("lda", "forest", "cnn"):
        assert _zeile(tabelle, "Stufe A LORO Fallzahl gerechnete Duelle", m).soll == 643
        assert _zeile(tabelle, "Stufe A LORO Fallzahl übersprungene Duelle", m).soll == 7
        assert _zeile(tabelle, "Stufe A Rennhälfte Fallzahl gerechnete Duelle", m).soll == 650
        assert _zeile(tabelle, "Stufe C Fallzahl Wechsel", m).soll == 9
        assert _zeile(tabelle, "Stufe B LORO Fallzahl Klassen", m).soll == 23
        assert _zeile(tabelle, "Stufe B LORO Fallzahl übersprungene Fahrer", m).soll == 0


def _fallzahl_ordner(tmp_path, duelle_ok=3, uebersprungen=1, wechsel=2, klassen=23, uebersprungene_fahrer=0, zeilen_b=1):
    """Alte und neue Ordner mit je gleichen Dateien für lda; Parameter gelten für den neuen Ordner."""
    alt, neu = tmp_path / "alt", tmp_path / "neu"
    alt.mkdir(), neu.mkdir()

    def duelle(ok, uebersprungen):
        return pd.DataFrame({"model": "lda", "accuracy": [0.5] * ok + [math.nan] * uebersprungen,
                             "status": ["ok"] * ok + ["zu wenige gemeinsame Rennen"] * uebersprungen})

    duelle(3, 1).to_csv(alt / "stage_a_loro.csv", index=False)
    duelle(3, 0).to_csv(alt / "stage_a_same_race_halves.csv", index=False)
    duelle(duelle_ok, uebersprungen).to_parquet(neu / "stufe_a_loro_lda.parquet")
    duelle(3, 0).to_parquet(neu / "stufe_a_same_race_halves_lda.parquet")
    pd.DataFrame({"share_as_driver": [0.1, 0.3], "share_as_new_team_driver": [0.2, 0.4]}).to_csv(alt / "stage_c_lda.csv", index=False)
    pd.DataFrame({"share_as_driver": [0.1, 0.3] * (wechsel // 2), "share_as_new_team_driver": [0.2, 0.4] * (wechsel // 2)}).to_parquet(neu / "stufe_c_lda.parquet")
    b = lambda n, k, u: pd.DataFrame([{"model": "lda", "accuracy": 0.4, "team_accuracy": 0.5, "top3": 0.7, "n_classes": n, "n_skipped": u}] * k)
    b(23, 1, 0).to_csv(alt / "stage_b_loro_lda.csv", index=False)
    b(klassen, zeilen_b, uebersprungene_fahrer).to_parquet(neu / "stufe_b_loro_lda.parquet")
    return abgleich(neu, alt)


def test_fallzahlen_stimmen_dann_ok(tmp_path):
    tabelle = _fallzahl_ordner(tmp_path)
    zeilen = tabelle[tabelle.groesse.str.contains("Fallzahl") & (tabelle.modell == "lda")]
    assert len(zeilen) == 6 and (zeilen.ok == True).all()          # noqa: E712


@pytest.mark.parametrize("aenderung, groesse", [
    ({"duelle_ok": 2}, "Stufe A LORO Fallzahl gerechnete Duelle"),
    ({"uebersprungen": 2}, "Stufe A LORO Fallzahl übersprungene Duelle"),
    ({"wechsel": 4}, "Stufe C Fallzahl Wechsel"),
    ({"klassen": 22}, "Stufe B LORO Fallzahl Klassen"),
    ({"uebersprungene_fahrer": 1}, "Stufe B LORO Fallzahl übersprungene Fahrer"),
])
def test_abweichende_fallzahl_ist_nicht_ok(tmp_path, aenderung, groesse):
    assert _zeile(_fallzahl_ordner(tmp_path, **aenderung), groesse, "lda").ok is False


def test_stufe_b_datei_mit_mehreren_zeilen_ist_nicht_ok(tmp_path):
    tabelle = _fallzahl_ordner(tmp_path, zeilen_b=2)
    for groesse in (B_LORO, "Stufe B LORO Team", "Stufe B LORO Top-3", "Stufe B LORO Fallzahl Klassen"):
        zeile = _zeile(tabelle, groesse, "lda")
        assert math.isnan(zeile.ist) and zeile.ok is False, groesse


# --- Abschlussprüfung des Textes gegen die Ausgaben des vollen Laufs ---

def test_herkunft_gelesen_oder_gerechnet_bestimmt_den_zeithinweis(tmp_path):
    nb = funktionen_laden({"ABGABE_ERGEBNISORDNER": str(tmp_path)})
    rechnen = lambda: pd.DataFrame({"a": [1]})
    nb["zwischenspeichern"]("tuning_x", rechnen)
    assert nb["ZWISCHENSPEICHER_HERKUNFT"]["tuning_x"] == "gerechnet"
    assert nb["rechenhinweis"](12.0, "tuning_x") == "Rechenzeit 12 s" and not nb["aus_zwischenspeicher"]("tuning_x")
    assert "Das CNN läuft ohne GPU auf der CPU" in nb["cnn_ort_satz"](1, "tuning_x")
    nb["zwischenspeichern"]("tuning_x", rechnen)
    assert nb["ZWISCHENSPEICHER_HERKUNFT"]["tuning_x"] == "gelesen" and nb["aus_zwischenspeicher"]("tuning_x")
    hinweis = nb["rechenhinweis"](0.0, "tuning_x")
    assert hinweis == nb["HINWEIS_GELESEN"] and "Rechenzeit" not in hinweis and "0 s" not in hinweis
    assert nb["cnn_ort_satz"](1, "tuning_x") == ""                 # ein gelesenes Ergebnis sagt nichts über den Rechenort
    assert not nb["aus_zwischenspeicher"]("gibt_es_nicht")        # ohne benutzten Zwischenspeicher steht die Zeit


def test_notebook_behauptet_keine_rechenzeit_aus_dem_zwischenspeicher():
    quelle = "\n".join(z.source for z in _zellen() if z.cell_type == "code")
    assert "nur die Lesezeit" not in quelle and "PNG nicht gespeichert" not in quelle
    assert "Das alte Projekt" not in "\n".join(z.source for z in _zellen()) and "Tuning-Skript des Projekts" not in quelle


def test_teamrelativ_heisst_nicht_fahrer_ohne_auto():
    alles = "\n".join(z.source for z in _zellen())
    for verneint in ("kein „Fahrer ohne Auto“", "nicht „Fahrer ohne Auto“"):
        alles = alles.replace(verneint, "")                 # nur verneint darf die Wendung noch vorkommen
    for text in ("Fahrer ohne Auto", "das Auto also herausgerechnet", "Das Auto ist herausgerechnet", "das Auto herausgerechnet"):
        assert text not in alles, text
    assert "kein „Fahrer ohne Auto“" in "\n".join(z.source for z in _zellen())


def test_neues_team_faellt_vergleicht_mit_dem_alten_team_wenn_bekannt():
    funktionen = funktionen_laden()
    ergebnis_b, wert_a, mittel_c = _tabellen_9(selbst=0.10)
    alt = pd.Series({"lda": 0.15, "forest": 0.15, "cnn": 0.15})            # Abfall nur 5 Punkte gegenüber dem alten Team
    mit_alt = {b["name"]: b for b in funktionen["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9, alt_c=alt)}["Im neuen Team fällt"]
    assert mit_alt["gilt"] is False and "alten Team (7.5)" in mit_alt["regel"] and "LDA" in mit_alt["je_modell"]["lda"][1]
    ohne = {b["name"]: b for b in funktionen["fazit_belege"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, _NAMEN_9)}["Im neuen Team fällt"]
    assert ohne["gilt"] is True and "unter allen Fahrern (Kapitel 6)" in ohne["regel"]
    assert "gewohnten Auto" not in ohne["je_modell"]["lda"][1]


def test_neuer_teamkollege_vorn_braucht_den_abstand_der_festlegung():
    knapp = _belege_9(selbst=0.10, kollege=0.15)["Neuer Teamkollege vorn"]
    deutlich = _belege_9(selbst=0.10, kollege=0.25)["Neuer Teamkollege vorn"]
    assert knapp["gilt"] is False and deutlich["gilt"] is True
    assert "10 Punkte" in deutlich["regel"]


def test_uebersicht_nennt_das_zufallsniveau_fuer_den_neuen_teamkollegen(nb):
    ergebnis_b, wert_a, mittel_c = _tabellen_9()
    ohne = nb["uebersicht_bauen"](ergebnis_b, wert_a, mittel_c, _MODELLE_9)
    mit = nb["uebersicht_bauen"](ergebnis_b, wert_a, mittel_c, _MODELLE_9, zufall_kollege=0.033)
    zeile = lambda tabelle: tabelle[tabelle["Maß"] == "als neuer Teamkollege"].iloc[0]
    assert pd.isna(zeile(ohne)["Zufall"]) and zeile(mit)["Zufall"] == pytest.approx(0.033)


def test_erwartung_neues_team_zaehlt_teamkollegen_je_rennen(nb):
    from collections import namedtuple
    runden = pd.DataFrame({"driver": ["A", "A", "B", "B", "C", "A"], "team": ["T", "T", "T", "T", "T", "Alt"],
                           "race_id": ["r1", "r2", "r1", "r2", "r2", "r0"]})
    wechsel = namedtuple("W", "driver new_team first_new_race chance")("A", "T", "r1", 0.1)
    erwartung = nb["erwartung_neues_team"](wechsel, runden, [])
    assert erwartung["Teamkollege"] == pytest.approx(0.1 * 1.5)           # r1: B; r2: B und C
    assert erwartung["anderes Rennen"] == pytest.approx(0.1 * 0.5)        # C war nur in r2 Teamkollege
    assert nb["erwartung_neues_team"](wechsel, runden, ["r2"])["Teamkollege"] == pytest.approx(0.1)      # Tuning-Rennen zählen nicht
