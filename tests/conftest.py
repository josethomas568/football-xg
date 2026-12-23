import pytest

import src.evaluate


@pytest.fixture(autouse=True)
def _isolated_split(tmp_path, monkeypatch):
    """Keep tests off the tracked split file: model_frame writes it as a side effect."""
    monkeypatch.setattr(src.evaluate, "SPLIT_PATH", tmp_path / "split.parquet")
