import urllib.error

import pytest

from src import load

BASE = "http://example.test/data"


def test_cache_json_fetches_then_reads_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_json", lambda url: {"a": 1})
    assert load.cache_json("competitions.json", tmp_path, BASE) == {"a": 1}
    assert (tmp_path / "competitions.json").exists()

    def boom(url):
        raise AssertionError("should not fetch")

    monkeypatch.setattr(load, "fetch_json", boom)
    assert load.cache_json("competitions.json", tmp_path, BASE) == {"a": 1}


def test_cache_json_atomic_on_failure(tmp_path, monkeypatch):
    def boom(url):
        raise RuntimeError("down")

    monkeypatch.setattr(load, "fetch_json", boom)
    with pytest.raises(RuntimeError):
        load.cache_json("competitions.json", tmp_path, BASE)
    assert list(tmp_path.rglob("*")) == []


def _tree(events_fail=()):
    tree = {
        f"{BASE}/competitions.json": [
            {"competition_id": 43, "season_id": 106}
        ],
        f"{BASE}/matches/43/106.json": [{"match_id": 1}, {"match_id": 2}],
        f"{BASE}/events/1.json": [{"id": "x"}],
        f"{BASE}/events/2.json": [{"id": "y"}],
    }

    def fake(url):
        if any(url.endswith(f"events/{m}.json") for m in events_fail):
            raise urllib.error.HTTPError(url, 404, "nf", None, None)
        return tree[url]

    return fake


def test_download_all_walks_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_json", _tree())
    assert load.download_all(tmp_path, BASE) == ([1, 2], [])
    for p in ["matches/43/106.json", "events/1.json", "events/2.json"]:
        assert (tmp_path / p).exists()


def test_download_all_continues_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_json", _tree(events_fail=[2]))
    assert load.download_all(tmp_path, BASE) == ([1], [2])
