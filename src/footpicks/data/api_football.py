"""Client API-Football v3 (v3.football.api-sports.io) : matchs, compositions, blessures/suspensions.

    PYTHONPATH=src python -m footpicks.data.api_football --daily [--keep 20]
    PYTHONPATH=src python -m footpicks.data.api_football --coverage

Garde-fous :
- budget journalier `api_football.daily_budget` (config.yaml), jour = UTC (remise à zéro de l'API à
  00:00 UTC) ; compteur persistant dans la table `api_usage` ; l'en-tête
  `x-ratelimit-requests-remaining` fait foi s'il est plus pessimiste ; `keep` = marge minimale à laisser ;
- cache disque de TOUTES les réponses (`data/raw/api_football/`), y compris les erreurs du jour ;
- 6,5 s entre deux requêtes (limite de l'offre Free : 10 requêtes/minute).

Ordre de consommation de `--daily` :
(a) matchs du jour et du lendemain (UTC) dans les 5 championnats, heure de coup d'envoi en UTC ;
(b) blessures/suspensions de ces dates (`injuries?date=`, 1 requête par date) et compositions des matchs
    qui commencent dans l'heure (`fixtures/lineups?fixture=`, 1 requête par match ; publiées ~20-40 min
    avant le coup d'envoi). L'offre Free REFUSE le paramètre `ids` (lots de 20) ;
(c) historique, de la saison la plus récente vers la plus ancienne (Free : 2022 à 2024 seulement) :
    passe 1 = `fixtures?league&season` + `injuries?league&season` (2 requêtes par championnat/saison),
    passe 2 = compositions match par match ; reprise via `af_progress` et `af_fixtures.details_fetched`.
Arrêt immédiat et verrou `_SUSPENDED.json` si l'API répond « account suspended ».

Les noms d'équipes sont appariés aux noms football-data (source `api_football` dans team_aliases.csv et
la table `team_names`), puis les matchs aux `match_id` de la table `matches`.
Ce module ne fait que LIRE des données : il ne place aucun pari.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from footpicks.config import load_config, path_of
from footpicks.data import usage
from footpicks.data.leagues import (
    ALL_SEASONS,
    CURRENT_SEASON,
    LEAGUES,
    season_from_year,
    season_start_year,
)
from footpicks.data.team_names import (
    ALIASES_CSV,
    propose_aliases,
    read_aliases,
    write_aliases,
)
from footpicks.data.usage import BudgetExceeded
from footpicks.secrets import MissingKeyError, get_key, install_log_redaction, mask

log = logging.getLogger("footpicks.data.api_football")
install_log_redaction()  # objection 20

BASE_URL = "https://v3.football.api-sports.io"
PROVIDER = "api_football"
KEY_NAME = "API_FOOTBALL_KEY"
DEFAULT_LEAGUE_IDS = {"EPL": 39, "L1": 61, "LIGA": 140, "BUN": 78, "SA": 135}
FREE_ENDPOINTS = {"status"}  # ne compte pas dans le quota (doc API-Football)
FINISHED = {"FT", "AET", "PEN"}
IDS_PER_CALL = 20
LONDON = ZoneInfo("Europe/London")

DDL = [
    """CREATE TABLE IF NOT EXISTS af_fixtures (
  fixture_id INTEGER PRIMARY KEY, league TEXT, season TEXT, af_league_id INTEGER, af_season INTEGER,
  kickoff_utc TEXT, date_london TEXT, status TEXT,
  home_id INTEGER, home_name TEXT, away_id INTEGER, away_name TEXT, home_goals INTEGER, away_goals INTEGER,
  home_team TEXT, away_team TEXT, match_id TEXT, in_matches INTEGER DEFAULT 0,
  details_fetched INTEGER DEFAULT 0, n_lineup_players INTEGER DEFAULT 0, updated_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_af_fixtures_ls ON af_fixtures(league, season)",
    "CREATE INDEX IF NOT EXISTS idx_af_fixtures_mid ON af_fixtures(match_id)",
    """CREATE TABLE IF NOT EXISTS af_lineups (
  fixture_id INTEGER NOT NULL, match_id TEXT, team_id INTEGER, team_name TEXT, formation TEXT, coach TEXT,
  player_id INTEGER, player_name TEXT, number INTEGER, pos TEXT, grid TEXT, starter INTEGER)""",
    "CREATE INDEX IF NOT EXISTS idx_af_lineups_fx ON af_lineups(fixture_id)",
    """CREATE TABLE IF NOT EXISTS af_injuries (
  fixture_id INTEGER, match_id TEXT, league TEXT, season TEXT, date_utc TEXT, team_id INTEGER, team_name TEXT,
  player_id INTEGER, player_name TEXT, type TEXT, reason TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_af_injuries_fx ON af_injuries(fixture_id)",
    """CREATE TABLE IF NOT EXISTS af_progress (
  league TEXT NOT NULL, season TEXT NOT NULL, step TEXT NOT NULL, status TEXT NOT NULL, detail TEXT,
  updated_at TEXT, PRIMARY KEY(league, season, step))""",
]


class ApiFootballError(RuntimeError):
    pass


class PlanRestricted(ApiFootballError):
    """Réponse `errors.plan` : l'offre ne couvre pas ce paramètre (souvent la saison)."""


class RateLimited(ApiFootballError):
    pass


class AccountSuspended(ApiFootballError):
    """`errors.access` « Your account is suspended » : plus AUCUN appel tant que le marqueur
    `data/raw/api_football/_SUSPENDED.json` n'a pas été supprimé à la main (après vérification du compte)."""


def league_ids() -> dict[str, int]:
    return dict(load_config().get("api_football", {}).get("league_ids") or DEFAULT_LEAGUE_IDS)


def _int(x: Any) -> int | None:
    try:
        return None if x is None or x == "" else int(x)
    except (TypeError, ValueError):
        return None


def _errors(payload: dict) -> dict | None:
    err = payload.get("errors")
    if not err:
        return None
    if isinstance(err, list):
        return {str(i): e for i, e in enumerate(err)}
    return dict(err)


def allowed_season_range(message: str) -> tuple[int, int] | None:
    """« Free plans do not have access to this season, try from 2022 to 2024. » -> (2022, 2024)."""
    m = re.search(r"from\s+(\d{4})\s+to\s+(\d{4})", message or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


# ---------------------------------------------------------------------------- client
class ApiFootballClient:
    """Requêtes GET avec cache disque, budget journalier et compteur persistant."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        cache_dir: Path | None = None,
        session: Any = None,
        daily_budget: int | None = None,
        keep: int = 0,
        min_interval: float | None = None,
        clock: Callable[[], datetime] | None = None,
        key: str | None = None,
        usage_db: Path | str | None = None,
    ) -> None:
        cfg = load_config().get("api_football", {})
        # compteur unique (objection 21) : state.sqlite, sauf base explicite (tests)
        self.usage_db = Path(usage_db or db_path or usage.counter_path())
        self.db_path = Path(db_path or path_of("db"))
        self.cache_dir = Path(cache_dir or path_of("raw") / "api_football")
        self.session = session or requests.Session()
        self.daily_budget = int(daily_budget if daily_budget is not None else cfg.get("daily_budget", 90))
        self.keep = int(keep)
        self.min_interval = float(min_interval if min_interval is not None
                                  else cfg.get("min_seconds_between_requests", 6.5))
        self.clock = clock or usage.utc_now
        self.key = key if key is not None else get_key(KEY_NAME, required=False)
        self.aliases_csv = ALIASES_CSV
        self.n_network = 0
        self._last = 0.0
        self.ucon = usage.connect(self.usage_db)
        self.con = usage.connect(self.db_path)
        for ddl in DDL:
            self.con.execute(ddl)
        self.con.commit()

    # -------------------------------------------------------------- budget
    def used_today(self, con: sqlite3.Connection | None = None) -> int:
        return usage.used_today(con or self.ucon, PROVIDER, self.clock())

    def remaining_header(self) -> int | None:
        return usage.day_row(self.ucon, PROVIDER, usage.utc_day(self.clock()))["header_remaining"]

    def allowance(self, con: sqlite3.Connection | None = None) -> int:
        """Nombre de requêtes encore autorisées aujourd'hui (budget, marge `keep`, en-tête)."""
        con = con or self.ucon
        used = self.used_today(con)
        left = self.daily_budget - used
        row = usage.day_row(con, PROVIDER, usage.utc_day(self.clock()))
        if row["header_remaining"] is not None:
            left = min(left, int(row["header_remaining"]) - self.keep)
        if row["header_limit"] is not None:  # l'en-tête « remaining » peut être en retard : compteur local
            left = min(left, int(row["header_limit"]) - used - self.keep)
        return max(left, 0)

    def check_budget(self, con: sqlite3.Connection | None = None) -> None:
        if self.allowance(con) <= 0:
            raise BudgetExceeded(
                f"API-Football : budget du jour atteint ({self.used_today()} requêtes utilisées, "
                f"budget {self.daily_budget}, marge {self.keep}, restant d'après l'API : "
                f"{self.remaining_header()}). Reprise demain (00:00 UTC).")

    # -------------------------------------------------------------- cache
    def cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        q = "&".join(f"{k}={params[k]}" for k in sorted(params)) or "_"
        q = re.sub(r"[^A-Za-z0-9=&._-]+", "_", q)
        return self.cache_dir / endpoint.replace("/", "__") / f"{q}.json"

    def _read_cache(self, path: Path, ttl: float | None) -> dict | None:
        if not path.exists():
            return None
        env = json.loads(path.read_text(encoding="utf-8"))
        fetched = datetime.fromisoformat(env["fetched_at"])
        now = self.clock()
        if env.get("error"):
            # une erreur (offre, paramètre) n'est pas redemandée le même jour UTC
            return env if usage.utc_day(fetched) == usage.utc_day(now) else None
        if ttl is not None and (now - fetched).total_seconds() > ttl:
            return None
        return env

    def _write_cache(self, path: Path, env: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(env, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    # -------------------------------------------------------------- GET
    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        if self._last and dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def get(self, endpoint: str, params: dict[str, Any] | None = None, ttl: float | None = None) -> dict:
        """Renvoie le JSON de l'API (depuis le cache s'il est valide). `ttl` en secondes, None = illimité."""
        params = dict(params or {})
        path = self.cache_path(endpoint, params)
        env = self._read_cache(path, ttl)
        if env is not None:
            log.debug("cache %s", path.name)
            return self._raise_or_payload(env)
        if not self.key:
            raise MissingKeyError(
                f"Clé {KEY_NAME} absente : aucune requête API-Football envoyée. Ajoutez `{KEY_NAME}=...` "
                "dans .env (dans le cloud claude.ai/code : `proxy-injected`, le proxy injecte la vraie clé).")
        marker = self.cache_dir / "_SUSPENDED.json"
        if marker.exists():
            raise AccountSuspended(f"compte API-Football signalé suspendu ({marker.read_text(encoding='utf-8')}) ; "
                                   f"aucun appel envoyé. Vérifier le compte puis supprimer {marker}.")
        free = endpoint in FREE_ENDPOINTS
        if not free:  # vérification + requête prévue comptées ensemble sous verrou (objection 21)
            usage.reserve(self.ucon, PROVIDER, 1, self.check_budget, now=self.clock())
        self._wait()
        url = f"{BASE_URL}/{endpoint}"
        log.info("GET %s %s (clé %s)", endpoint, params, mask(self.key))
        try:
            resp = self.session.get(url, headers={"x-apisports-key": self.key}, params=params, timeout=60)
        except requests.RequestException as exc:
            raise ApiFootballError(f"réseau : {exc}") from exc
        self.n_network += 0 if free else 1
        h = {k.lower(): v for k, v in (resp.headers or {}).items()}
        usage.adjust(self.ucon, PROVIDER, 0, None, now=self.clock(),
                     header_limit=_int(h.get("x-ratelimit-requests-limit")),
                     header_remaining=_int(h.get("x-ratelimit-requests-remaining")))
        if resp.status_code == 429:
            raise RateLimited("HTTP 429 (limite par minute ou par jour)")
        if resp.status_code != 200:
            raise ApiFootballError(f"HTTP {resp.status_code} sur {endpoint}")
        payload = resp.json()
        env = {"fetched_at": self.clock().isoformat(timespec="seconds"), "endpoint": endpoint,
               "params": params, "error": _errors(payload), "payload": payload}
        self._write_cache(path, env)
        try:
            return self._raise_or_payload(env)
        except AccountSuspended as exc:
            self._write_cache(marker, {"fetched_at": env["fetched_at"], "error": str(exc)})
            raise

    @staticmethod
    def _raise_or_payload(env: dict) -> dict:
        err = env.get("error")
        if err:
            msg = "; ".join(f"{k}: {v}" for k, v in err.items())
            if "access" in err or "suspended" in msg.lower():
                raise AccountSuspended(msg)
            if "plan" in err:
                raise PlanRestricted(msg)
            if "rateLimit" in err or "requests" in err:
                raise RateLimited(msg)
            raise ApiFootballError(msg)
        return env["payload"]

    def get_all_pages(self, endpoint: str, params: dict[str, Any], ttl: float | None = None) -> list[dict]:
        first = self.get(endpoint, params, ttl)
        items = list(first.get("response") or [])
        total = int((first.get("paging") or {}).get("total") or 1)
        for page in range(2, total + 1):
            items += list(self.get(endpoint, params | {"page": page}, ttl).get("response") or [])
        return items


# ---------------------------------------------------------------------------- parsing
def _utc_iso(s: str | None) -> str | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_fixtures(items: Iterable[dict], leagues_by_id: dict[int, str] | None = None) -> pd.DataFrame:
    by_id = leagues_by_id or {v: k for k, v in league_ids().items()}
    rows = []
    for it in items:
        fx, lg, tm, gl = it.get("fixture", {}), it.get("league", {}), it.get("teams", {}), it.get("goals", {})
        code = by_id.get(_int(lg.get("id")))
        if code is None:
            continue
        ko = _utc_iso(fx.get("date"))
        date_london = (datetime.fromisoformat(ko.replace("Z", "+00:00")).astimezone(LONDON).strftime("%Y-%m-%d")
                       if ko else None)
        rows.append({
            "fixture_id": _int(fx.get("id")), "league": code, "af_league_id": _int(lg.get("id")),
            "af_season": _int(lg.get("season")),
            "season": season_from_year(int(lg["season"])) if lg.get("season") else None,
            "kickoff_utc": ko, "date_london": date_london,
            "status": (fx.get("status") or {}).get("short"),
            "home_id": _int((tm.get("home") or {}).get("id")), "home_name": (tm.get("home") or {}).get("name"),
            "away_id": _int((tm.get("away") or {}).get("id")), "away_name": (tm.get("away") or {}).get("name"),
            "home_goals": _int(gl.get("home")), "away_goals": _int(gl.get("away")),
        })
    return pd.DataFrame(rows)


def parse_lineups(fixture_id: int, lineups: Iterable[dict]) -> list[dict]:
    rows = []
    for team_lu in lineups or []:
        team = team_lu.get("team") or {}
        for key, starter in (("startXI", 1), ("substitutes", 0)):
            for p in team_lu.get(key) or []:
                pl = p.get("player") or {}
                rows.append({
                    "fixture_id": fixture_id, "team_id": _int(team.get("id")), "team_name": team.get("name"),
                    "formation": team_lu.get("formation"), "coach": (team_lu.get("coach") or {}).get("name"),
                    "player_id": _int(pl.get("id")), "player_name": pl.get("name"), "number": _int(pl.get("number")),
                    "pos": pl.get("pos"), "grid": pl.get("grid"), "starter": starter,
                })
    return rows


def parse_injuries(items: Iterable[dict], leagues_by_id: dict[int, str] | None = None) -> list[dict]:
    by_id = leagues_by_id or {v: k for k, v in league_ids().items()}
    rows = []
    for it in items:
        pl, tm, fx, lg = it.get("player", {}), it.get("team", {}), it.get("fixture", {}), it.get("league", {})
        rows.append({
            "fixture_id": _int(fx.get("id")), "league": by_id.get(_int(lg.get("id"))),
            "season": season_from_year(int(lg["season"])) if lg.get("season") else None,
            "date_utc": _utc_iso(fx.get("date")), "team_id": _int(tm.get("id")), "team_name": tm.get("name"),
            "player_id": _int(pl.get("id")), "player_name": pl.get("name"),
            "type": pl.get("type"), "reason": pl.get("reason"),
        })
    return rows


# ---------------------------------------------------------------------------- stockage
def _now_iso(client: ApiFootballClient) -> str:
    return client.clock().isoformat(timespec="seconds")


def store_fixtures(client: ApiFootballClient, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    cols = list(df.columns)
    upd = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "fixture_id")
    recs = [tuple(None if pd.isna(v) else v for v in r) + (_now_iso(client),)
            for r in df[cols].itertuples(index=False, name=None)]
    client.con.executemany(
        f"INSERT INTO af_fixtures ({', '.join(cols)}, updated_at) VALUES ({', '.join('?' * (len(cols) + 1))}) "
        f"ON CONFLICT(fixture_id) DO UPDATE SET {upd}, updated_at=excluded.updated_at", recs)
    client.con.commit()
    return len(recs)


def store_lineups(client: ApiFootballClient, fixture_id: int, rows: list[dict]) -> None:
    con = client.con
    con.execute("DELETE FROM af_lineups WHERE fixture_id = ?", (fixture_id,))
    mid = con.execute("SELECT match_id FROM af_fixtures WHERE fixture_id = ?", (fixture_id,)).fetchone()
    cols = ["fixture_id", "team_id", "team_name", "formation", "coach", "player_id", "player_name", "number",
            "pos", "grid", "starter"]
    con.executemany(
        f"INSERT INTO af_lineups (match_id, {', '.join(cols)}) VALUES (?, {', '.join('?' * len(cols))})",
        [((mid[0] if mid else None),) + tuple(r[c] for c in cols) for r in rows])
    con.execute("UPDATE af_fixtures SET details_fetched = 1, n_lineup_players = ? WHERE fixture_id = ?",
                (len(rows), fixture_id))
    con.commit()


def store_injuries(client: ApiFootballClient, rows: list[dict], *, league: str | None = None,
                   season: str | None = None, fixture_ids: Iterable[int] | None = None) -> int:
    con = client.con
    if league and season:
        con.execute("DELETE FROM af_injuries WHERE league = ? AND season = ?", (league, season))
    for fid in fixture_ids or []:
        con.execute("DELETE FROM af_injuries WHERE fixture_id = ?", (fid,))
    cols = ["fixture_id", "league", "season", "date_utc", "team_id", "team_name", "player_id", "player_name",
            "type", "reason"]
    con.executemany(
        f"INSERT INTO af_injuries ({', '.join(cols)}, match_id) VALUES ({', '.join('?' * len(cols))}, "
        "(SELECT match_id FROM af_fixtures f WHERE f.fixture_id = ?))",
        [tuple(r[c] for c in cols) + (r["fixture_id"],) for r in rows])
    con.commit()
    return len(rows)


def set_progress(client: ApiFootballClient, league: str, season: str, step: str, status: str,
                 detail: str = "") -> None:
    client.con.execute(
        "INSERT INTO af_progress VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(league, season, step) DO UPDATE SET "
        "status=excluded.status, detail=excluded.detail, updated_at=excluded.updated_at",
        (league, season, step, status, detail, _now_iso(client)))
    client.con.commit()


def get_progress(client: ApiFootballClient, league: str, season: str, step: str) -> str | None:
    r = client.con.execute("SELECT status FROM af_progress WHERE league=? AND season=? AND step=?",
                           (league, season, step)).fetchone()
    return r[0] if r else None


# ---------------------------------------------------------------------------- appariement
def _fd_matches(con: sqlite3.Connection, league: str, season: str) -> pd.DataFrame:
    try:
        return pd.read_sql_query(
            "SELECT match_id, league, season, date, home_team, away_team, fthg, ftag FROM matches "
            "WHERE league = ? AND season = ?", con, params=(league, season))
    except (sqlite3.OperationalError, pd.errors.DatabaseError):
        return pd.DataFrame(columns=["match_id", "league", "season", "date", "home_team", "away_team",
                                     "fthg", "ftag"])


def match_fixtures(client: ApiFootballClient, league: str, season: str, aliases_csv: Path | None = None,
                   source: str = PROVIDER) -> dict:
    """Apparie noms d'équipes et matchs API-Football d'un championnat/saison aux données football-data.

    Les nouveaux alias (nom différent du nom canonique) sont ajoutés à team_aliases.csv avec `verified=0`.
    Si la saison n'est pas dans `matches` (ex. base absente), on se rabat sur la saison précédente pour les noms.
    """
    con = client.con
    aliases_csv = aliases_csv or client.aliases_csv
    af = pd.read_sql_query("SELECT * FROM af_fixtures WHERE league = ? AND season = ?", con,
                           params=(league, season))
    if af.empty:
        return {"fixtures": 0, "matched": 0, "unresolved": []}
    fd = _fd_matches(con, league, season)
    fd_names = fd
    if fd.empty:
        prev = ALL_SEASONS[max(ALL_SEASONS.index(season) - 1, 0)] if season in ALL_SEASONS else season
        fd_names = _fd_matches(con, league, prev).assign(season=season)
    us_like = pd.DataFrame({
        "league": league, "season": season, "us_home": af["home_name"], "us_away": af["away_name"],
        "us_date": af["date_london"], "us_hg": af["home_goals"].astype(float),
        "us_ag": af["away_goals"].astype(float)})
    frozen = read_aliases(aliases_csv)
    aliases, unresolved = propose_aliases(us_like, fd_names, frozen, source=source)
    known = {(a.source, a.league, a.source_name) for a in frozen}
    new = [a for a in aliases if (a.source, a.league, a.source_name) not in known and a.source_name != a.canonical]
    if new:
        for a in new:
            log.warning("alias %s proposé (à vérifier) : %s %r -> %r [%s]", source, a.league, a.source_name,
                        a.canonical, a.method)
        write_aliases(frozen + new, aliases_csv)
    if _has_table(con, "team_names"):
        con.executemany("INSERT OR REPLACE INTO team_names (source, source_name, canonical) VALUES (?, ?, ?)",
                        [(source, a.source_name, a.canonical) for a in aliases])
    amap = {a.source_name: a.canonical for a in aliases}
    af["home_team"] = af["home_name"].map(amap)
    af["away_team"] = af["away_name"].map(amap)
    # match_id : rencontre de `matches` (mêmes équipes, date ±1 j) ou identifiant du contrat calculé.
    fd_idx = {(r.home_team, r.away_team): (r.match_id, r.date) for r in fd.itertuples()}
    out = []
    for r in af.itertuples():
        mid, inm = None, 0
        if isinstance(r.home_team, str) and isinstance(r.away_team, str):
            hit = fd_idx.get((r.home_team, r.away_team))
            if hit and r.date_london and abs((pd.Timestamp(hit[1]) - pd.Timestamp(r.date_london)).days) <= 1:
                mid, inm = hit[0], 1
            elif r.date_london:
                mid = f"{league}_{r.date_london}_{r.home_team}_{r.away_team}".replace(" ", "_")
        out.append((r.home_team if isinstance(r.home_team, str) else None,
                    r.away_team if isinstance(r.away_team, str) else None, mid, inm, int(r.fixture_id)))
    con.executemany("UPDATE af_fixtures SET home_team=?, away_team=?, match_id=?, in_matches=? WHERE fixture_id=?",
                    out)
    con.execute("UPDATE af_lineups SET match_id = (SELECT match_id FROM af_fixtures f WHERE "
                "f.fixture_id = af_lineups.fixture_id) WHERE fixture_id IN (SELECT fixture_id FROM af_fixtures "
                "WHERE league = ? AND season = ?)", (league, season))
    con.execute("UPDATE af_injuries SET match_id = (SELECT match_id FROM af_fixtures f WHERE "
                "f.fixture_id = af_injuries.fixture_id) WHERE fixture_id IN (SELECT fixture_id FROM af_fixtures "
                "WHERE league = ? AND season = ?)", (league, season))
    con.commit()
    if unresolved:
        log.error("noms API-Football non appariés : %s", unresolved)
    n_in = sum(o[3] for o in out)
    return {"fixtures": len(out), "matched": n_in, "unresolved": unresolved}


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


# ---------------------------------------------------------------------------- étapes
def fetch_day(client: ApiFootballClient, day: str, ttl: float = 3 * 3600) -> pd.DataFrame:
    """(a) Matchs d'une date (UTC) dans les 5 championnats : UN appel `fixtures?date=` (toutes ligues),
    filtré localement sur les 5 ids — 1 requête au lieu de 5 (`date&league&season`)."""
    items = client.get_all_pages("fixtures", {"date": day, "timezone": "UTC"}, ttl)
    df = parse_fixtures(items)
    store_fixtures(client, df)
    return df


def fetch_lineups(client: ApiFootballClient, fixture_ids: list[int], ttl: float | None = None) -> int:
    """(b)/(c) Compositions, 1 requête par match (`fixtures/lineups?fixture=`) : l'offre Free refuse
    le paramètre `ids` (lots de 20)."""
    n = 0
    for fid in fixture_ids:
        payload = client.get("fixtures/lineups", {"fixture": int(fid)}, ttl)
        store_lineups(client, int(fid), parse_lineups(int(fid), payload.get("response")))
        n += 1
    return n


def fetch_injuries_day(client: ApiFootballClient, day: str, ttl: float | None = 3 * 3600) -> int:
    """(b) Blessures et suspensions d'une date, toutes ligues (1 requête), filtrées sur les 5 championnats."""
    rows = [r for r in parse_injuries(client.get_all_pages("injuries", {"date": day}, ttl)) if r["league"]]
    fids = {r["fixture_id"] for r in rows} | {
        x[0] for x in client.con.execute("SELECT fixture_id FROM af_fixtures WHERE substr(kickoff_utc, 1, 10) = ?",
                                         (day,))}
    return store_injuries(client, rows, fixture_ids=sorted(f for f in fids if f is not None))


def _season_restriction(client: ApiFootballClient, season: str, exc: PlanRestricted) -> None:
    """Refus « this season » : marque la saison, et toutes celles hors de la plage annoncée, sans autre appel."""
    rng = allowed_season_range(str(exc))
    for ss in ALL_SEASONS:
        y = season_start_year(ss)
        if ss == season or (rng and not (rng[0] <= y <= rng[1])):
            for lg in LEAGUES:
                set_progress(client, lg, ss, "fixtures", f"forbidden: {exc}")


def fetch_season_lists(client: ApiFootballClient, league: str, season: str) -> None:
    """(c, passe 1) Liste des matchs et blessures/suspensions d'un championnat/saison (2 requêtes), avec reprise."""
    lid, year = league_ids()[league], season_start_year(season)
    ttl = 24 * 3600 if season == CURRENT_SEASON else None
    if get_progress(client, league, season, "fixtures") != "done" or season == CURRENT_SEASON:
        items = client.get_all_pages("fixtures", {"league": lid, "season": year}, ttl)
        store_fixtures(client, parse_fixtures(items))
        set_progress(client, league, season, "fixtures", "done", f"{len(items)} matchs")
    res = match_fixtures(client, league, season)
    log.info("%s %s : %d matchs API-Football, %d appariés à `matches`", league, season, res["fixtures"],
             res["matched"])
    if get_progress(client, league, season, "injuries") not in ("done",) and not str(
            get_progress(client, league, season, "injuries")).startswith("forbidden"):
        try:
            items = client.get_all_pages("injuries", {"league": lid, "season": year}, ttl)
        except PlanRestricted as exc:
            set_progress(client, league, season, "injuries", f"forbidden: {exc}")
            return
        n = store_injuries(client, parse_injuries(items), league=league, season=season)
        set_progress(client, league, season, "injuries", "done", f"{n} lignes")


def pending_lineups(client: ApiFootballClient, season: str) -> list[int]:
    return [r[0] for r in client.con.execute(
        "SELECT fixture_id FROM af_fixtures WHERE season=? AND details_fetched=0 AND status IN "
        f"({', '.join('?' * len(FINISHED))}) ORDER BY kickoff_utc DESC", (season, *sorted(FINISHED)))]


def history_order() -> list[str]:
    return list(reversed(ALL_SEASONS))


def season_allowed(client: ApiFootballClient, season: str) -> bool:
    st = {get_progress(client, lg, season, "fixtures") for lg in LEAGUES}
    return not any(s and s.startswith("forbidden") for s in st)


def run_daily(client: ApiFootballClient, history: bool = True) -> dict:
    """Consomme le budget du jour dans l'ordre des priorités (a) → (b) → (c)."""
    report: dict[str, Any] = {"start_used": client.used_today(), "steps": [], "refused": []}
    now = client.clock()
    days = [usage.utc_day(now), usage.utc_day(now + timedelta(days=1))]
    try:
        # (a) matchs du jour et du lendemain
        frames = []
        for d in days:
            try:
                frames.append(fetch_day(client, d))
            except PlanRestricted as exc:
                log.warning("fixtures?date=%s refusé par l'offre : %s", d, exc)
                report["refused"].append(f"fixtures?date={d}: {exc}")
        upcoming = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        report["upcoming"] = len(upcoming)
        if not upcoming.empty:
            for (lg, ss), _g in upcoming.groupby(["league", "season"]):
                match_fixtures(client, lg, ss)
        report["steps"].append("a")
        # (b) blessures/suspensions (1 requête par date), puis compositions des matchs qui viennent de
        #     commencer ou commencent dans l'heure (publiées ~20-40 min avant le coup d'envoi)
        for d in days:
            try:
                fetch_injuries_day(client, d)
            except PlanRestricted as exc:
                report["refused"].append(f"injuries?date={d}: {exc}")
        if not upcoming.empty:
            ko = pd.to_datetime(upcoming["kickoff_utc"], utc=True)
            near = upcoming[(ko <= now + timedelta(hours=1)) & (ko >= now - timedelta(hours=3))]
            try:
                fetch_lineups(client, [int(x) for x in near["fixture_id"]], ttl=1800)
            except PlanRestricted as exc:
                report["refused"].append(f"fixtures/lineups: {exc}")
        report["steps"].append("b")
        # (c) historique progressif, de la saison la plus récente vers la plus ancienne :
        #     passe 1 = listes de matchs + blessures (2 requêtes par championnat/saison),
        #     passe 2 = compositions match par match.
        if history:
            for season in history_order():
                for league in LEAGUES:
                    if not season_allowed(client, season):
                        break
                    try:
                        fetch_season_lists(client, league, season)
                    except PlanRestricted as exc:
                        if "season" in str(exc):
                            _season_restriction(client, season, exc)
                            log.warning("saison %s non couverte par l'offre : %s", season, exc)
                            report["refused"].append(f"saison {season}: {exc}")
                        else:
                            raise
            report["steps"].append("c1")
            for season in history_order():
                if season_allowed(client, season):
                    fetch_lineups(client, pending_lineups(client, season))
            report["steps"].append("c2")
    except BudgetExceeded as exc:
        log.warning("%s", exc)
        report["stopped"] = str(exc)
    except RateLimited as exc:
        log.warning("limite de débit : %s", exc)
        report["stopped"] = str(exc)
    except ApiFootballError as exc:  # refus d'offre, compte suspendu, HTTP… : arrêt propre
        log.error("arrêt : %s", exc)
        report["stopped"] = f"{type(exc).__name__} : {exc}"
    report["end_used"] = client.used_today()
    report["network"] = client.n_network
    report["remaining_header"] = client.remaining_header()
    return report


# ---------------------------------------------------------------------------- couverture
def coverage(con: sqlite3.Connection, seasons: Iterable[str] | None = None) -> pd.DataFrame:
    """Part des matchs de `matches` couverts par API-Football (appariés, compos, blessures connues)."""
    seasons = list(seasons or [s for s in ALL_SEASONS if s != CURRENT_SEASON])
    q = f"""
    SELECT m.league, m.season, COUNT(*) AS n,
      SUM(f.fixture_id IS NOT NULL) AS af,
      SUM(COALESCE(f.n_lineup_players, 0) > 0) AS lineups,
      SUM(p.status = 'done') AS injuries_fetched,
      SUM(EXISTS(SELECT 1 FROM af_injuries i WHERE i.fixture_id = f.fixture_id)) AS with_injuries
    FROM matches m
    LEFT JOIN af_fixtures f ON f.match_id = m.match_id AND f.in_matches = 1
    LEFT JOIN af_progress p ON p.league = m.league AND p.season = m.season AND p.step = 'injuries'
    WHERE m.season IN ({', '.join('?' * len(seasons))})
    GROUP BY m.league, m.season ORDER BY m.season, m.league"""
    df = pd.read_sql_query(q, con, params=seasons)
    for c in ["af", "lineups", "injuries_fetched", "with_injuries"]:
        df[f"pct_{c}"] = (100 * df[c].fillna(0) / df["n"]).round(1)
    return df


# ---------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="API-Football : consommation du budget du jour (lecture seule)")
    ap.add_argument("--daily", action="store_true", help="(a) matchs J/J+1, (b) compos/blessures, (c) historique")
    ap.add_argument("--no-history", action="store_true", help="ne fait que (a) et (b)")
    ap.add_argument("--keep", type=int, default=0, help="marge minimale de requêtes à laisser (en-tête API)")
    ap.add_argument("--status", action="store_true", help="appel /status (gratuit) : offre et quota")
    ap.add_argument("--coverage", action="store_true", help="affiche la couverture de la base")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction()  # après basicConfig : urllib3 bridé à WARNING + filtre sur le handler racine
    try:
        client = ApiFootballClient(keep=args.keep)
        if not client.key:
            print(f"Clé {KEY_NAME} absente (.env) : rien à faire. Le reste de l'outil fonctionne sans.")
            return 0
        if args.status:
            st = client.get("status", ttl=0)
            r = st.get("response") or {}
            print(f"offre : {(r.get('subscription') or {}).get('plan')} ; requêtes : {r.get('requests')}")
        if args.daily:
            rep = run_daily(client, history=not args.no_history)
            print(f"requêtes envoyées : {rep['network']} ; utilisées aujourd'hui : {rep['end_used']} ; "
                  f"restant (API) : {rep['remaining_header']} ; étapes : {rep['steps']}"
                  + (f" ; arrêt : {rep['stopped']}" if rep.get("stopped") else ""))
        if args.coverage:
            cov = coverage(client.con)
            print(cov.to_string(index=False))
    except MissingKeyError as exc:
        print(str(exc))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
