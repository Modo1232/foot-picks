"""Récupération des xG par match sur understat.com (avec cache disque du JSON brut).

Deux méthodes, essayées dans cet ordre :
1. l'endpoint JSON `https://understat.com/getLeagueData/{league}/{year}` (en-tête
   `X-Requested-With: XMLHttpRequest`), utilisé par le site depuis 2025 ;
2. la page `https://understat.com/league/{league}/{year}` qui contenait historiquement
   `var datesData = JSON.parse('...')` (chaîne échappée en `\\xNN`).

Le JSON mis en cache est toujours la liste « dates » (un objet par match), quel que soit
le format d'origine, dans `data/raw/understat/{league}_{year}.json`.
"""
from __future__ import annotations

import codecs
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from footpicks.config import path_of
from footpicks.data.http import PoliteClient
from footpicks.data.leagues import (
    ALL_SEASONS,
    CURRENT_SEASON,
    LEAGUES,
    UNDERSTAT_CODES,
    season_from_year,
    season_start_year,
)

log = logging.getLogger("footpicks.data.understat")

API_URL = "https://understat.com/getLeagueData/{league}/{year}"
PAGE_URL = "https://understat.com/league/{league}/{year}"
MAX_REQUESTS = 55

_DATES_RE = re.compile(r"var\s+datesData\s*=\s*JSON\.parse\('(?P<data>.*?)'\)", re.S)

COLUMNS = [
    "understat_id", "league", "season", "us_datetime", "us_date",
    "us_home", "us_away", "us_hg", "us_ag", "home_xg", "away_xg",
]


class UnderstatUnavailable(RuntimeError):
    """Le site répond par une page de maintenance ou un format inconnu."""


def raw_dir() -> Path:
    return path_of("raw") / "understat"


def cache_path(league: str, season: str, root: Path | None = None) -> Path:
    return (root or raw_dir()) / f"{UNDERSTAT_CODES[league]}_{season_start_year(season)}.json"


# ---------------------------------------------------------------------------- extraction
def extract_dates_from_html(html: str) -> list[dict[str, Any]]:
    """Extrait `datesData` d'une page de championnat (ancien format)."""
    m = _DATES_RE.search(html)
    if not m:
        if "come back soon" in html.lower():
            raise UnderstatUnavailable("page de maintenance Understat")
        raise UnderstatUnavailable("datesData introuvable dans la page")
    decoded = codecs.decode(m.group("data"), "unicode_escape")
    # unicode_escape produit du latin-1 : on ré-interprète les octets en UTF-8.
    try:
        decoded = decoded.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    data = json.loads(decoded)
    if not isinstance(data, list):
        raise UnderstatUnavailable("datesData n'est pas une liste")
    return data


def extract_dates_from_api(text: str) -> list[dict[str, Any]]:
    """Extrait la liste des matchs de la réponse JSON de getLeagueData."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        if "come back soon" in text.lower():
            raise UnderstatUnavailable("page de maintenance Understat") from exc
        raise UnderstatUnavailable("réponse getLeagueData non JSON") from exc
    if isinstance(payload, dict) and isinstance(payload.get("dates"), list):
        return payload["dates"]
    if isinstance(payload, list):
        return payload
    raise UnderstatUnavailable("clé 'dates' absente de la réponse getLeagueData")


def fetch(
    league: str,
    season: str,
    client: PoliteClient,
    root: Path | None = None,
    force: bool = False,
) -> Path:
    """Télécharge (si besoin) et met en cache la liste des matchs d'un championnat/saison."""
    path = cache_path(league, season, root)
    if path.exists() and not force and season != CURRENT_SEASON:
        return path
    code, year = UNDERSTAT_CODES[league], season_start_year(season)
    errors: list[str] = []
    dates: list[dict[str, Any]] | None = None
    resp = client.get(
        API_URL.format(league=code, year=year),
        headers={"X-Requested-With": "XMLHttpRequest", "Referer": PAGE_URL.format(league=code, year=year)},
    )
    try:
        if resp.status_code != 200:
            raise UnderstatUnavailable(f"HTTP {resp.status_code}")
        dates = extract_dates_from_api(resp.text)
    except UnderstatUnavailable as exc:
        errors.append(f"API: {exc}")
        if "maintenance" in str(exc):
            raise UnderstatUnavailable("; ".join(errors)) from exc
        resp = client.get(PAGE_URL.format(league=code, year=year))
        try:
            dates = extract_dates_from_html(resp.text)
        except UnderstatUnavailable as exc2:
            errors.append(f"page: {exc2}")
            raise UnderstatUnavailable("; ".join(errors)) from exc2
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dates, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log.info("Understat %s %s : %d matchs mis en cache", code, year, len(dates))
    return path


def fetch_all(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    client: PoliteClient | None = None,
    root: Path | None = None,
) -> dict[tuple[str, str], Path]:
    """Télécharge ce qui manque, dans la limite de MAX_REQUESTS requêtes de données par exécution.

    S'arrête dès la première page de maintenance (inutile d'insister).
    """
    client = client or PoliteClient()
    out: dict[tuple[str, str], Path] = {}
    n_fetch = 0
    for season in seasons or ALL_SEASONS:
        for league in leagues or LEAGUES:
            path = cache_path(league, season, root)
            if path.exists() and season != CURRENT_SEASON:
                out[(league, season)] = path
                continue
            if n_fetch >= MAX_REQUESTS:
                log.warning("quota Understat (%d) atteint ; %s %s reporté à la prochaine exécution",
                            MAX_REQUESTS, league, season)
                continue
            n_fetch += 1
            try:
                out[(league, season)] = fetch(league, season, client, root)
            except UnderstatUnavailable as exc:
                log.error("Understat indisponible (%s %s) : %s — xG non récupérés", league, season, exc)
                return out
    return out


# ---------------------------------------------------------------------------- parsing
def _f(x: Any) -> float | None:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def parse_dates(dates: list[dict[str, Any]], league: str, season: str) -> pd.DataFrame:
    """Liste « dates » Understat -> DataFrame (matchs joués uniquement)."""
    rows = []
    for d in dates:
        if not d.get("isResult", True):
            continue
        h, a = d.get("h", {}) or {}, d.get("a", {}) or {}
        goals, xg = d.get("goals", {}) or {}, d.get("xG", {}) or {}
        dt = str(d.get("datetime", ""))
        rows.append({
            "understat_id": str(d.get("id")),
            "league": league,
            "season": season,
            "us_datetime": dt,
            "us_date": dt[:10],
            "us_home": str(h.get("title", "")).strip(),
            "us_away": str(a.get("title", "")).strip(),
            "us_hg": _f(goals.get("h")),
            "us_ag": _f(goals.get("a")),
            "home_xg": _f(xg.get("h")),
            "away_xg": _f(xg.get("a")),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def load_cached(path: Path, league: str, season: str) -> pd.DataFrame:
    return parse_dates(json.loads(path.read_text(encoding="utf-8")), league, season)


def load_all(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    frames = []
    for season in seasons or ALL_SEASONS:
        for league in leagues or LEAGUES:
            p = cache_path(league, season, root)
            if p.exists():
                frames.append(load_cached(p, league, season))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "UnderstatUnavailable", "fetch", "fetch_all", "load_all", "parse_dates",
    "extract_dates_from_api", "extract_dates_from_html", "season_from_year",
]
