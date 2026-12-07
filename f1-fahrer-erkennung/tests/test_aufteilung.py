"""Tests für src/aufteilung.py: Training und Test teilen sich nie ein Rennen."""
import numpy as np
import pytest

from src.aufteilung import je_rennen_ein_test, nach_saison, pruefe_keine_ueberschneidung, rennen_in_gruppen
from tests.kuenstliche_daten import kuenstliche_runden


def test_je_rennen_ein_test_trennt_die_rennen_und_testet_jede_runde_einmal():
    runden = kuenstliche_runden()
    getestet = []
    for training, test in je_rennen_ein_test(runden):
        assert not set(runden.iloc[training]["race_id"]) & set(runden.iloc[test]["race_id"])
        getestet += list(test)
    assert sorted(getestet) == list(range(len(runden)))


def test_rennen_in_gruppen_haelt_jedes_rennen_zusammen():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    aufteilungen = list(rennen_in_gruppen(runden, anzahl_gruppen=4))
    assert len(aufteilungen) == 4
    for training, test in aufteilungen:
        assert not set(runden.iloc[training]["race_id"]) & set(runden.iloc[test]["race_id"])


def test_nach_saison_trennt_die_jahre():
    runden = kuenstliche_runden(anzahl_rennen=8, rennen_je_jahr=2)
    training, test = nach_saison(runden, [2022, 2023], 2024)
    assert set(runden.iloc[training]["year"]) == {2022, 2023} and set(runden.iloc[test]["year"]) == {2024}


def test_pruefe_keine_ueberschneidung_findet_gemeinsame_zeilen_und_rennen():
    runden = kuenstliche_runden()
    with pytest.raises(AssertionError):
        pruefe_keine_ueberschneidung(runden, np.array([0, 1, 2]), np.array([2, 3]))
    with pytest.raises(AssertionError):                        # gleiches Rennen, andere Zeilen
        pruefe_keine_ueberschneidung(runden, np.array([0]), np.array([1]))


def test_aufteilung_liefert_positionen_auch_bei_luecken_im_index():
    runden = kuenstliche_runden().iloc[::2]                    # Index mit Lücken
    for _, test in je_rennen_ein_test(runden):
        assert test.max() < len(runden)
