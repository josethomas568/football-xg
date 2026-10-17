import json
import os
import urllib.error

import pytest

from src import load

BASE = "http://example.test/data"


def _b(obj):
    return json.dumps(obj).encode()


def test_cache_json_fetches_then_reads_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_bytes", lambda url: _b({"a": 1}))
    assert load.cache_json("competitions.json", tmp_path, BASE) == {"a": 1}
    assert (tmp_path / "competitions.json").exists()

    def boom(url):
        raise AssertionError("should not fetch")

    monkeypatch.setattr(load, "fetch_bytes", boom)
    assert load.cache_json("competitions.json", tmp_path, BASE) == {"a": 1}


def test_cache_json_writes_upstream_bytes_verbatim(tmp_path, monkeypatch):
    raw = b'{"b":   2,\n "a": [1,  2]}\n'  # odd whitespace/key order survive only if not re-serialised
    monkeypatch.setattr(load, "fetch_bytes", lambda url: raw)
    assert load.cache_json("x.json", tmp_path, BASE) == {"b": 2, "a": [1, 2]}
    assert (tmp_path / "x.json").read_bytes() == raw


def test_cache_json_atomic_on_fetch_failure(tmp_path, monkeypatch):
    def boom(url):
        raise RuntimeError("down")

    monkeypatch.setattr(load, "fetch_bytes", boom)
    with pytest.raises(RuntimeError):
        load.cache_json("competitions.json", tmp_path, BASE)
    assert list(tmp_path.rglob("*")) == []


def test_cache_json_atomic_on_write_failure(tmp_path, monkeypatch):
    """Fail after the temp file is written, at the replace step: nothing may be left."""
    monkeypatch.setattr(load, "fetch_bytes", lambda url: _b({"a": 1}))

    def bad_replace(src, dst):
        assert os.path.exists(src)  # the temp file really was written
        raise OSError("disk gone")

    monkeypatch.setattr(load.os, "replace", bad_replace)
    with pytest.raises(OSError):
        load.cache_json("events/1.json", tmp_path, BASE)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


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
        return _b(tree[url])

    return fake


def test_download_all_walks_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_bytes", _tree())
    assert load.download_all(tmp_path, BASE) == ([1, 2], [])
    for p in ["matches/43/106.json", "events/1.json", "events/2.json"]:
        assert (tmp_path / p).exists()


def test_download_all_continues_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_bytes", _tree(events_fail=[2]))
    assert load.download_all(tmp_path, BASE) == ([1], [2])


def test_download_all_skips_cached_events_without_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "fetch_bytes", _tree())
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "1.json").write_text("{not json")  # would raise if parsed

    real = load.fetch_bytes

    def no_events_1(url):
        assert not url.endswith("events/1.json"), "refetched cached events"
        return real(url)

    monkeypatch.setattr(load, "fetch_bytes", no_events_1)
    assert load.download_all(tmp_path, BASE) == ([1, 2], [])
    assert (tmp_path / "events" / "1.json").read_text() == "{not json"
