"""Lader für die Tests des Abgabe-Notebooks: führt die Zellen mit Tag „funktionen“ aus und gibt den Namensraum zurück."""
import os
from pathlib import Path

import nbformat

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "ML_proF1_Schala_Janik.ipynb"
# Alle Variablen, die das Notebook liest oder setzt; sie werden nach dem Laden auf den alten Stand zurückgesetzt.
_VARIABLEN = ("ABGABE_PROBELAUF", "ABGABE_NEU_RECHNEN", "ABGABE_PROJEKTORDNER", "ABGABE_ERGEBNISORDNER",
              "ABGABE_EXTRAKTION", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def funktionen_laden(umgebung: dict[str, str] | None = None) -> dict:
    """Führt alle Code-Zellen mit Tag „funktionen“ in Reihenfolge in einem neuen Namensraum aus."""
    alt = {name: os.environ.get(name) for name in _VARIABLEN}
    for name in _VARIABLEN:
        os.environ.pop(name, None)
    os.environ.update(umgebung or {})
    try:
        namensraum: dict = {"__name__": "abgabe_notebook"}
        for zelle in nbformat.read(NOTEBOOK, as_version=4).cells:
            if zelle.cell_type == "code" and "funktionen" in zelle.metadata.get("tags", []):
                exec(compile(zelle.source, f"<zelle {zelle.get('id', '')}>", "exec"), namensraum)
        return namensraum
    finally:
        for name, wert in alt.items():
            if wert is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = wert
