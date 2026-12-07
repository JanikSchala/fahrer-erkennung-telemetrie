import pytest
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


def test_require_names_missing_file_and_script(tmp_path):
    # Review: ohne results/ brachen die Notebooks mit unklarer Meldung ab
    from src.results import require
    (tmp_path / "stage_c_lda.csv").write_text("a\n1\n")
    require("stage_c_lda.csv", result_dir=tmp_path)                    # vorhanden: kein Fehler
    with pytest.raises(FileNotFoundError, match=r"stage_b_loro_lda\.csv.*scripts\.run_stage_b"):
        require("stage_c_lda.csv", "stage_b_loro_lda.csv", result_dir=tmp_path)


def test_require_prepared_points_to_notebook_02(tmp_path, monkeypatch):
    import src.results as results
    monkeypatch.setattr(results, "AUFBEREITETE_DATEN", tmp_path / "prepared.parquet")
    with pytest.raises(FileNotFoundError, match="Notebook 02"):
        results.require("prepared.parquet", result_dir=tmp_path)


def test_require_names_extension_scripts(tmp_path):
    from src.results import require
    with pytest.raises(FileNotFoundError) as e:
        require("explore_ext_cross.csv", "explore_traffic.csv", result_dir=tmp_path)
    assert "scripts.explore_extension" in str(e.value) and "scripts.explore_traffic" in str(e.value)
