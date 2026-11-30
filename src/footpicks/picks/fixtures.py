"""Matchs à venir et résultats récents depuis football-data.co.uk (gratuit, sans clé).

* ``fixtures.csv`` (https://www.football-data.co.uk/fixtures.csv) : matchs des prochains jours, toutes
  divisions ; sert à savoir QUELS championnats jouent un jour donné (pour ne payer que ces relevés
  The Odds API) et de liste de secours quand The Odds API ne suffit pas.
* CSV de la saison en cours (``mmz4281/2627/*.csv``) : résultats pour ``settle`` et l'historique du
  Dixon-Coles live. La base principale n'est PAS réécrite (elle peut servir à d'autres calculs).

Client poli (robots.txt, User-Agent, 3 s entre requêtes). Aucun pari, aucun bookmaker contacté.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from footpicks.config import path_of
from footpicks.data import football_data
from footpicks.data.http import PoliteClient
from footpicks.data.leagues import CURRENT_SEASON, FD_CODES, LEAGUES

log = logging.getLogger("footpicks.picks.fixtures")

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
DIV_TO_LEAGUE = {v: k for k, v in FD_CODES.items()}


def fixtures_cache(day: str) -> Path:
    return path_of("raw") / "football_data" / "fixtures" / f"fixtures_{day}.csv"


def parse_fixtures(raw: bytes | str) -> pd.DataFrame:
    """fixtures.csv -> schéma canonique (championnats suivis uniquement, saison en cours)."""
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    df = pd.read_csv(io.StringIO(text), dtype=str)
    if df.empty or "Div" not in df.columns:
        return pd.DataFrame(columns=football_data.CANONICAL_COLUMNS)
    parts = []
    for div, g in df.groupby("Div"):
        lg = DIV_TO_LEAGUE.get(str(div).strip())
        if lg is None:
            continue
        parts.append(football_data.parse_csv(g.to_csv(index=False), lg, CURRENT_SEASON))
    if not parts:
        return pd.DataFrame(columns=football_data.CANONICAL_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def load_fixtures(day: str, client: PoliteClient | None = None, offline: bool = False) -> pd.DataFrame:
    """Matchs à venir (cache du jour ; téléchargé au plus une fois par jour). Vide si indisponible."""
    p = fixtures_cache(day)
    if not p.exists() and not offline:
        try:
            resp = (client or PoliteClient()).get(FIXTURES_URL)
            if resp.status_code == 200 and b"<html" not in resp.content[:500].lower():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(resp.content)
            else:
                log.warning("fixtures.csv indisponible (HTTP %s)", resp.status_code)
        except Exception as exc:  # noqa: BLE001 - réseau : mode dégradé
            log.warning("fixtures.csv indisponible : %s", type(exc).__name__)
    if not p.exists():
        return pd.DataFrame(columns=football_data.CANONICAL_COLUMNS)
    try:
        return parse_fixtures(p.read_bytes())
    except Exception as exc:  # noqa: BLE001
        log.warning("fixtures.csv illisible : %s", exc)
        return pd.DataFrame(columns=football_data.CANONICAL_COLUMNS)


def leagues_playing(fixtures: pd.DataFrame, day: str) -> dict[str, int]:
    """{championnat: nombre de matchs le jour ``day``}, trié par nombre décroissant."""
    if fixtures.empty:
        return {}
    n = fixtures[fixtures["date"] == day].groupby("league").size().sort_values(ascending=False)
    return {str(k): int(v) for k, v in n.items()}


def calendar(fx: pd.DataFrame | None, con=None) -> pd.DataFrame:
    """Calendrier de contrôle des appariements (objection 18) : matchs à venir de fixtures.csv
    (football-data) + ``af_fixtures`` (API-Football, base principale attachée sous ``fd`` ou base
    directe), au format league, date (Londres), home_team, away_team (noms canoniques)."""
    cols = ["league", "date", "home_team", "away_team"]
    parts = []
    if fx is not None and not fx.empty:
        parts.append(fx[cols].astype(str))
    if con is not None:
        for table in ("fd.af_fixtures", "af_fixtures"):
            try:
                af = pd.read_sql_query(f"SELECT league, date_london AS date, home_team, away_team FROM {table} "
                                       "WHERE home_team IS NOT NULL AND away_team IS NOT NULL", con)
            except Exception:  # noqa: BLE001 - table absente
                continue
            parts.append(af.astype(str))
            break
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)


def refresh_current_season(client: PoliteClient | None = None, offline: bool = False) -> pd.DataFrame:
    """Résultats de la saison en cours (CSV re-téléchargés sauf ``offline``)."""
    frames = []
    client = None if offline else (client or PoliteClient())
    for lg in LEAGUES:
        p = football_data.cache_path(lg, CURRENT_SEASON)
        if client is not None:
            try:
                p = football_data.download(lg, CURRENT_SEASON, client)
            except Exception as exc:  # noqa: BLE001 - réseau : on garde le cache
                log.warning("%s %s : téléchargement impossible (%s), cache utilisé", lg, CURRENT_SEASON,
                            type(exc).__name__)
        if p.exists():
            frames.append(football_data.parse_csv(p, lg, CURRENT_SEASON))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=football_data.CANONICAL_COLUMNS)


def load_history(offline: bool = False, current: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tous les matchs joués : base principale (saisons terminées) + saison en cours à jour."""
    from footpicks.data import load_matches

    hist = load_matches()
    cur = current if current is not None else refresh_current_season(offline=offline)
    if cur is not None and not cur.empty:
        hist = hist[hist["season"].astype(str) != CURRENT_SEASON]
        cur = cur.copy()
        cur["kickoff"] = pd.to_datetime(cur["kickoff"], errors="coerce")
        hist = pd.concat([hist, cur[[c for c in cur.columns if c in hist.columns]]], ignore_index=True)
    hist["season"] = hist["season"].astype(str)
    return hist
