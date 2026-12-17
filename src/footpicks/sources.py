"""Automatic, polite download of football-data.co.uk CSV files.

What is downloaded (plain CSV files the site publishes for this purpose, never HTML pages):
- https://www.football-data.co.uk/mmz4281/{season}/{league}.csv : results + odds of a season;
- https://www.football-data.co.uk/fixtures.csv                  : upcoming matches + odds.

Politeness rules:
- past seasons are downloaded once and never again (they no longer change);
- the current season and the fixtures file at most once every `refresh_hours` (default 12);
- at least `min_seconds_between_requests` between two requests, a clear User-Agent;
- any HTTP error keeps the previous copy: the daily run degrades, it does not crash.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://www.football-data.co.uk"
USER_AGENT = "foot-picks/0.2 (personal research project; 1 run per day)"
_last_request = [0.0]


def season_code(date: pd.Timestamp) -> str:
    """Season code used by football-data: 2026-12-17 -> '2627'."""
    start = date.year if date.month >= 7 else date.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def recent_seasons(today: pd.Timestamp, n: int) -> list[str]:
    """The current season and the n-1 previous ones, oldest first."""
    start = today.year if today.month >= 7 else today.year - 1
    return [f"{(y % 100):02d}{((y + 1) % 100):02d}" for y in range(start - n + 1, start + 1)]


def _fresh(path: Path, hours: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < hours * 3600


def download(url: str, dest: Path, min_interval: float = 3.0, timeout: float = 30.0) -> bool:
    """Download `url` to `dest` (atomic write). Returns False on any error, keeping the old file."""
    wait = _last_request[0] + min_interval - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
        if not body.lstrip(b"\xef\xbb\xbf \r\n").startswith(b"Div"):
            print(f"  ! {url}: unexpected content, kept previous copy")
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(dest)
        return True
    except Exception as e:  # network errors must not stop the daily run
        print(f"  ! {url}: {e}; kept previous copy" if dest.exists() else f"  ! {url}: {e}")
        return False


def update_history(raw_dir: Path, leagues: list[str], today: pd.Timestamp, n_seasons: int,
                   refresh_hours: float = 12, min_interval: float = 3.0) -> list[Path]:
    """Make sure raw_dir holds {season}_{league}.csv for the last n_seasons. Returns the files."""
    files = []
    current = season_code(today)
    for season in recent_seasons(today, n_seasons):
        for lg in leagues:
            dest = Path(raw_dir) / f"{season}_{lg}.csv"
            needed = not dest.exists() if season != current else not _fresh(dest, refresh_hours)
            if needed:
                ok = download(f"{BASE}/mmz4281/{season}/{lg}.csv", dest, min_interval)
                print(f"  {'downloaded' if ok else 'FAILED'} {dest.name}")
            if dest.exists():
                files.append(dest)
    return files


def update_fixtures(dest: Path, refresh_hours: float = 12, min_interval: float = 3.0) -> Path | None:
    if not _fresh(dest, refresh_hours):
        ok = download(f"{BASE}/fixtures.csv", dest, min_interval)
        print(f"  {'downloaded' if ok else 'FAILED'} {dest.name}")
    return dest if dest.exists() else None
