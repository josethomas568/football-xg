"""Download StatsBomb open data into data/raw/ with an atomic on-disk cache."""
import json
import logging
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"
RAW_DIR = Path("data/raw")

log = logging.getLogger(__name__)


def fetch_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def cache_json(rel_path: str, raw_dir: Path = RAW_DIR, base_url: str = BASE_URL) -> Any:
    target = Path(raw_dir) / rel_path
    if target.exists():
        with open(target) as f:
            return json.load(f)
    payload = fetch_bytes(f"{base_url}/{rel_path}")
    data = json.loads(payload)  # validate before anything touches disk
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=target.parent, delete=False, suffix=".tmp"
        ) as tmp:
            tmp_name = tmp.name
            tmp.write(payload)  # upstream bytes as-is: raw stays untouched
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return data


def download_all(
    raw_dir: Path = RAW_DIR, base_url: str = BASE_URL, workers: int = 6
) -> tuple[list[int], list[int]]:
    raw_dir = Path(raw_dir)
    competitions = cache_json("competitions.json", raw_dir, base_url)
    pairs = sorted(
        {(c["competition_id"], c["season_id"]) for c in competitions}
    )
    match_ids: set[int] = set()
    for cid, sid in pairs:
        try:
            matches = cache_json(f"matches/{cid}/{sid}.json", raw_dir, base_url)
        except Exception as exc:
            log.warning("matches %s/%s failed: %s", cid, sid, exc)
            continue
        match_ids.update(m["match_id"] for m in matches)

    def one(mid: int) -> tuple[int, bool]:
        if (raw_dir / f"events/{mid}.json").exists():
            return mid, True  # cached: don't re-parse GBs of JSON just to discard it
        try:
            cache_json(f"events/{mid}.json", raw_dir, base_url)  # result discarded
            return mid, True
        except Exception as exc:
            log.warning("events %s failed: %s", mid, exc)
            return mid, False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, sorted(match_ids)))
    return (
        sorted(m for m, ok in results if ok),
        sorted(m for m, ok in results if not ok),
    )


def main() -> None:
    ok, failed = download_all()
    print(f"{len(ok)} matches cached, {len(failed)} failed")


if __name__ == "__main__":
    main()
