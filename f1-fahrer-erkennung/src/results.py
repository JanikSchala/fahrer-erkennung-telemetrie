"""Ergebnis-Cache: teure Tabellen einmal rechnen, danach aus CSV laden."""
from pathlib import Path
from typing import Callable

from src.konstanten import AUFBEREITETE_DATEN, ERGEBNISORDNER

import pandas as pd


def cached(path: Path, compute: Callable[[], pd.DataFrame], recompute: bool = False) -> pd.DataFrame:
    """Lädt path, wenn vorhanden; sonst compute() ausführen und als CSV speichern."""
    path = Path(path)
    if path.exists() and not recompute:
        return pd.read_csv(path)
    df = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


SCRIPTS = {"prepared.parquet": "Notebook 02, schreibt data/prepared.parquet", "tuning_stage_a_": "scripts.run_tuning_stage_a", "tuning_": "scripts.run_tuning",
           "stage_a_": "scripts.run_stage_a", "stage_b_": "scripts.run_stage_b", "confusion_": "Notebook 04",
           "stage_c_rest": "Notebook 05", "stage_c.csv": "Notebook 05", "stage_c_": "scripts.run_stage_c",
           "importance_": "scripts.run_interpret", "lasso_": "scripts.run_interpret",
           "learning_curve": "scripts.run_interpret", "lda_projection": "scripts.run_interpret",
           "explore_traffic": "scripts.explore_traffic", "explore_ext_": "scripts.explore_extension"}


def require(*names: str, result_dir: Path = ERGEBNISORDNER) -> None:
    """Prüft, dass die Ergebnisdateien vorliegen; sonst ein Fehler, der sagt, womit sie entstehen."""
    path = lambda n: AUFBEREITETE_DATEN if n == "prepared.parquet" else Path(result_dir) / n
    missing = [n for n in names if not path(n).exists()]
    if missing:
        where = lambda n: next((v for k, v in SCRIPTS.items() if n.startswith(k)), "README, Abschnitt Neu rechnen")
        raise FileNotFoundError("Es fehlen: " + "; ".join(f"{n} (aus {where(n)})" for n in missing)
                                + ". Siehe README, Abschnitt „Neu rechnen“.")
