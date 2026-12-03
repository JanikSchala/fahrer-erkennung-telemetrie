"""Ergebnis-Cache: teure Tabellen einmal rechnen, danach aus CSV laden."""
from pathlib import Path
from typing import Callable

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
