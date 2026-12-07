from src.konstanten import merkmalsspalten, einheitlicher_teamname


def test_merkmalsspalten_stehen_je_kanal_hintereinander_und_dann_die_kennzahlen():
    spalten = merkmalsspalten()
    assert len(spalten) == 4 * 400 + 5 == 1605
    assert spalten[0] == "speed_000" and spalten[399] == "speed_399"
    assert spalten[400] == "throttle_000" and spalten[800] == "brake_000" and spalten[1200] == "gear_000"
    assert spalten[1599] == "gear_399"
    assert spalten[1600:] == ["thr_mean", "thr_full", "brk_mean", "gear_changes", "thr_mod"]
    grobes_raster = merkmalsspalten(rasterpunkte=100)
    assert len(grobes_raster) == 405 and grobes_raster[100] == "throttle_000"


def test_zeitmessung_gehoert_zu_den_beschreibenden_spalten():
    from src.konstanten import BESCHREIBENDE_SPALTEN, ZEITMESSUNG_SPALTEN
    assert ZEITMESSUNG_SPALTEN == ("sector1_s", "sector2_s", "sector3_s", "trap_i1", "trap_i2", "trap_fl", "trap_st")
    assert set(ZEITMESSUNG_SPALTEN) <= set(BESCHREIBENDE_SPALTEN)


def test_neue_namen_desselben_teams_werden_zusammengefasst():
    assert einheitlicher_teamname("Alfa Romeo") == einheitlicher_teamname("Kick Sauber")
    assert einheitlicher_teamname("AlphaTauri") == einheitlicher_teamname("RB") == einheitlicher_teamname("Racing Bulls")
    assert einheitlicher_teamname("Red Bull Racing") != einheitlicher_teamname("RB")
    assert einheitlicher_teamname("Unbekannt GmbH") == "Unbekannt GmbH"


def test_kontrollspalten_enthalten_den_drs_anteil():
    from src.konstanten import BESCHREIBENDE_SPALTEN, KONTROLL_SPALTEN, ZEITMESSUNG_SPALTEN
    assert KONTROLL_SPALTEN == ZEITMESSUNG_SPALTEN + ("drs_open",)
    assert set(KONTROLL_SPALTEN) <= set(BESCHREIBENDE_SPALTEN)


def test_teamnamen_von_2018_bis_2021_zeigen_auf_das_heutige_team():
    assert einheitlicher_teamname("Force India") == "Aston Martin"
    assert einheitlicher_teamname("Racing Point") == "Aston Martin"
    assert einheitlicher_teamname("Renault") == "Alpine"
    assert einheitlicher_teamname("Toro Rosso") == "Racing Bulls"
