import pandas as pd

from src.results import cached


def test_cached_computes_once_then_loads(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return pd.DataFrame({"a": [1, 2]})
    p = tmp_path / "sub" / "x.csv"
    first = cached(p, compute)
    second = cached(p, compute)
    assert len(calls) == 1 and p.exists()
    assert second["a"].tolist() == [1, 2] == first["a"].tolist()
    cached(p, compute, recompute=True)
    assert len(calls) == 2
