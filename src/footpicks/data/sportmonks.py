"""Client Sportmonks Football API v3 : ligues couvertes, matchs du jour, compositions officielles.

    PYTHONPATH=src python -m footpicks.data.sportmonks --test        (1 à 2 appels : /leagues + matchs du jour)
    PYTHONPATH=src python -m footpicks.data.sportmonks --backfill 14 (compos des 14 derniers jours, 1 appel/jour)

Offre Football FREE de l'utilisateur : Superliga (DK), Premiership (SCO) et des « top leagues tournantes »
(actuellement Premier League et Bundesliga), 180 appels par heure. Documentation v3 (vérifiée le 01/12/2026) :
- base ``https://api.sportmonks.com/v3/football`` ; authentification par l'en-tête ``Authorization: <token>``
  (jeton brut, SANS « Bearer »). Le paramètre d'URL ``api_token`` est facultatif : il n'est JAMAIS utilisé ici,
  donc aucune URL ne contient le jeton (ni dans le cache, ni dans une exception, ni dans un journal) ;
- ``GET /fixtures/date/{YYYY-MM-DD}`` (jour UTC par défaut), paginé (``per_page`` ≤ 50, ``pagination.has_more``),
  includes séparés par « ; » : ``participants;lineups;sidelined;state`` ; ``filters=fixtureLeagues:8,82`` ;
- lineups : ``type_id`` 11 = titulaire, 12 = remplaçant ; participants : ``meta.location`` = home/away ;
- quota par ENTITÉ et par heure (fenêtre ouverte par la 1re requête) ; la réponse contient
  ``rate_limit {remaining, resets_in_seconds, requested_entity}`` ; 401 = jeton, 403 = hors offre, 429 = quota.

Garde-fous : budget ``sportmonks.hourly_budget`` (fenêtre glissante de 60 min, toutes entités confondues, donc
plus strict que l'API) et ``daily_budget``, vérifiés ET comptés sous verrou ``BEGIN IMMEDIATE`` dans le compteur
unique (``usage.counter_path()``) AVANT l'appel ; le ``rate_limit`` de la réponse fait foi s'il est plus
pessimiste. Cache disque ``data/raw/sportmonks/`` (jamais de jeton dedans). Sans jeton : aucune requête,
``MissingKeyError`` (mode dégradé, jamais bloquant).

Appariement : source ``sportmonks`` dans team_aliases.csv, mêmes règles sûres que The Odds API
(``best_match_safe``, injectivité, match existant à la date) ; un alias NON vérifié n'est jamais utilisé pour
une proposition. Ce module ne fait que LIRE des données : il ne place aucun pari.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from footpicks.config import load_config, path_of
from footpicks.data import usage
from footpicks.data.team_names import (
    ALIASES_CSV,
    mapping_is_safe,
    read_aliases,
    verified_map,
)
from footpicks.data.usage import BudgetExceeded
from footpicks.secrets import (
    MissingKeyError,
    get_key,
    install_log_redaction,
    mask,
    redact,
)

log = logging.getLogger("footpicks.data.sportmonks")
install_log_redaction()

BASE_URL = "https://api.sportmonks.com/v3/football"
PROVIDER = "sportmonks"
KEY_NAME = "SPORTMONKS_API_TOKEN"
DEFAULT_LEAGUE_IDS = {"EPL": 8, "BUN": 82, "L1": 301, "SA": 384, "LIGA": 564}
FIXTURE_INCLUDES = "participants;lineups;sidelined;state"
STARTER, BENCH = 11, 12
LONDON = ZoneInfo("Europe/London")
# Alias acceptés pour une proposition : Sportmonks vérifiés, ou même nom vérifié à la main pour API-Football.
SAFE_SOURCES = (PROVIDER, "api_football")

DDL = [
    """CREATE TABLE IF NOT EXISTS sm_fixtures (
  fixture_id INTEGER PRIMARY KEY, league_id INTEGER, league TEXT, kickoff_utc TEXT, date_london TEXT, state TEXT,
  home_id INTEGER, home_name TEXT, away_id INTEGER, away_name TEXT, n_lineup INTEGER DEFAULT 0, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS sm_lineups (
  fixture_id INTEGER NOT NULL, team_id INTEGER NOT NULL, player_id INTEGER NOT NULL, player_name TEXT,
  starter INTEGER NOT NULL, PRIMARY KEY(fixture_id, team_id, player_id))""",
    "CREATE INDEX IF NOT EXISTS idx_sm_lineups_team ON sm_lineups(team_id)",
]


class SportmonksError(RuntimeError):
    """Erreur Sportmonks. Le message ne contient jamais le jeton (ni d'URL : le jeton n'y est jamais)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SportmonksAuthError(SportmonksError):
    """HTTP 401 : jeton absent, faux ou supprimé."""


class PlanRestricted(SportmonksError):
    """HTTP 403 : ressource hors de l'offre (ligue non couverte ce jour-là, include payant…)."""


class RateLimited(SportmonksError):
    """HTTP 429 : quota horaire de l'entité atteint."""


def cfg(config: dict | None = None) -> dict:
    return (config or load_config()).get("sportmonks", {}) or {}


def league_ids(config: dict | None = None) -> dict[str, int]:
    return {k: int(v) for k, v in (cfg(config).get("league_ids") or DEFAULT_LEAGUE_IDS).items()}


def _int(x: Any) -> int | None:
    try:
        return None if x is None or x == "" else int(float(x))
    except (TypeError, ValueError):
        return None


class _TokenFilter(logging.Filter):
    """Dernier rempart : remplace la valeur exacte du jeton par *** dans tout message journalisé."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self.token = token

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if self.token and self.token in msg:
            record.msg, record.args = msg.replace(self.token, "***"), None
        return True


# ---------------------------------------------------------------------------- client
class SportmonksClient:
    """GET avec cache disque, budget horaire/journalier sous verrou et compteur persistant unique."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        cache_dir: Path | None = None,
        session: Any = None,
        hourly_budget: int | None = None,
        daily_budget: int | None = None,
        clock: Callable[[], datetime] | None = None,
        token: str | None = None,
        usage_db: Path | str | None = None,
        min_interval: float | None = None,
        keep: int = 0,
        config: dict | None = None,
    ) -> None:
        c = cfg(config)
        self.config = config
        self.usage_db = Path(usage_db or db_path or usage.counter_path())
        self.db_path = Path(db_path or path_of("db"))
        self.cache_dir = Path(cache_dir or path_of("raw") / "sportmonks")
        self.session = session or requests.Session()
        self.hourly_budget = int(hourly_budget if hourly_budget is not None else c.get("hourly_budget", 150))
        self.daily_budget = int(daily_budget if daily_budget is not None else c.get("daily_budget", 1200))
        self.min_interval = float(min_interval if min_interval is not None
                                  else c.get("min_seconds_between_requests", 1.0))
        self.keep = int(keep)
        self.clock = clock or usage.utc_now
        self.__token = (token if token is not None else get_key(KEY_NAME, required=False)) or ""
        if self.__token:
            flt = _TokenFilter(self.__token)
            for obj in (log, logging.getLogger("urllib3"), logging.getLogger("requests"),
                        logging.getLogger("footpicks"), *logging.getLogger().handlers):
                if not any(isinstance(x, _TokenFilter) and x.token == self.__token for x in obj.filters):
                    obj.addFilter(flt)
        self.aliases_csv = ALIASES_CSV
        self.n_network = 0
        self.last_status: int | None = None
        self.last_rate_limit: dict[str, Any] | None = None
        self._last = 0.0
        self.ucon = usage.connect(self.usage_db)
        self.con = usage.connect(self.db_path)
        for ddl in DDL:
            self.con.execute(ddl)
        self.con.commit()

    def __repr__(self) -> str:  # jamais le jeton
        return f"SportmonksClient(token={mask(self.__token)}, hourly_budget={self.hourly_budget})"

    @property
    def has_token(self) -> bool:
        return bool(self.__token)

    def _scrub(self, text: str) -> str:
        text = redact(str(text))
        return text.replace(self.__token, "***") if self.__token else text

    # -------------------------------------------------------------- budget
    def used_last_hour(self, con: sqlite3.Connection | None = None) -> int:
        return usage.used_in_window(con or self.ucon, PROVIDER, 3600, self.clock())

    def used_today(self, con: sqlite3.Connection | None = None) -> int:
        return usage.used_today(con or self.ucon, PROVIDER, self.clock())

    def allowance(self, con: sqlite3.Connection | None = None) -> int:
        """Appels encore autorisés : budget horaire glissant, budget du jour, ``rate_limit`` de l'API."""
        con = con or self.ucon
        left = min(self.hourly_budget - self.used_last_hour(con), self.daily_budget - self.used_today(con))
        api_left = usage.rate_limit_remaining(con, PROVIDER, self.clock())
        if api_left is not None:
            left = min(left, api_left - self.keep)
        return max(left, 0)

    def check_budget(self, con: sqlite3.Connection | None = None) -> None:
        if self.allowance(con) <= 0:
            raise BudgetExceeded(
                f"Sportmonks : appel refusé ({self.used_last_hour(con)} appels sur les 60 dernières minutes, "
                f"budget {self.hourly_budget}/h ; {self.used_today(con)} aujourd'hui, budget {self.daily_budget}/j ; "
                f"restant d'après l'API : {usage.rate_limit_remaining(con or self.ucon, PROVIDER, self.clock())}).")

    # -------------------------------------------------------------- cache
    def cache_path(self, path: str, params: dict[str, Any]) -> Path:
        q = "&".join(f"{k}={params[k]}" for k in sorted(params)) or "_"
        q = re.sub(r"[^A-Za-z0-9=&._-]+", "_", q)[:180]
        return self.cache_dir / re.sub(r"[^A-Za-z0-9_-]+", "__", path.strip("/")) / f"{q}.json"

    def _read_cache(self, p: Path, ttl: float | None) -> dict | None:
        if not p.exists():
            return None
        try:
            env = json.loads(p.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(env["fetched_at"])
        except (ValueError, KeyError, OSError):
            return None
        now = self.clock()
        if env.get("error"):  # refus d'offre (403) : pas redemandé le même jour UTC
            return env if usage.utc_day(fetched) == usage.utc_day(now) else None
        if ttl is not None and (now - fetched).total_seconds() > ttl:
            return None
        return env

    def _write_cache(self, p: Path, env: dict) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(env, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    # -------------------------------------------------------------- GET
    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        if self._last and dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()

    def _note_rate_limit(self, body: Any, headers: dict[str, str]) -> None:
        rl = body.get("rate_limit") if isinstance(body, dict) else None
        remaining = _int((rl or {}).get("remaining"))
        if remaining is None:
            remaining = _int(headers.get("x-ratelimit-remaining"))
        if remaining is None:
            return
        entity = (rl or {}).get("requested_entity") or "?"
        resets = (rl or {}).get("resets_in_seconds")
        self.last_rate_limit = {"remaining": remaining, "entity": entity, "resets_in_seconds": resets}
        usage.set_rate_limit(self.ucon, PROVIDER, entity, remaining, _int(resets), now=self.clock())

    def _api_message(self, body: Any) -> str:
        msg = body.get("message") if isinstance(body, dict) else None
        return f" ({self._scrub(str(msg))[:200]})" if msg else ""

    def get(self, path: str, params: dict[str, Any] | None = None, ttl: float | None = None) -> dict:
        """JSON de l'API (depuis le cache s'il est valide). ``ttl`` en secondes (None = illimité, 0 = frais)."""
        params = dict(params or {})
        if any(k.lower() == "api_token" for k in params):
            raise ValueError("le jeton passe UNIQUEMENT par l'en-tête Authorization")
        cpath = self.cache_path(path, params)
        env = self._read_cache(cpath, ttl) if ttl != 0 else None
        if env is not None:
            log.debug("cache %s", cpath.name)
            return self._raise_or_payload(env)
        if not self.__token:
            raise MissingKeyError(f"Jeton {KEY_NAME} absent : aucune requête Sportmonks envoyée (mode dégradé). "
                                  "Il se crée dans les Secrets GitHub du dépôt (docs/TELEGRAM.md, section Sportmonks).")
        # vérification + appel prévu comptés ensemble sous verrou, AVANT l'appel (compteur unique)
        usage.reserve(self.ucon, PROVIDER, 1, self.check_budget, now=self.clock(), log_call=True)
        self._wait()
        url = f"{BASE_URL}/{path.lstrip('/')}"
        log.info("GET %s %s (jeton %s)", path, params, mask(self.__token))
        try:
            resp = self.session.get(url, headers={"Authorization": self.__token, "Accept": "application/json"},
                                    params=params, timeout=60)
        except requests.RequestException as exc:
            raise SportmonksError(f"réseau : {type(exc).__name__}") from None
        self.n_network += 1
        self.last_status = int(resp.status_code)
        try:
            body = resp.json()
        except ValueError:
            body = {}
        h = {str(k).lower(): v for k, v in (resp.headers or {}).items()}
        self._note_rate_limit(body, h)
        st = self.last_status
        if st == 200:
            env = {"fetched_at": self.clock().isoformat(timespec="seconds"), "path": path, "params": params,
                   "error": None, "payload": body}
            self._write_cache(cpath, env)
            return body
        detail = self._api_message(body)
        if st == 401:
            raise SportmonksAuthError(f"HTTP 401 : jeton {KEY_NAME} refusé{detail}", 401)
        if st == 403:
            env = {"fetched_at": self.clock().isoformat(timespec="seconds"), "path": path, "params": params,
                   "error": {"status": 403, "message": detail.strip(" ()")}, "payload": None}
            self._write_cache(cpath, env)
            raise PlanRestricted(f"HTTP 403 : hors de l'offre{detail}", 403)
        if st == 429:
            raise RateLimited(f"HTTP 429 : quota horaire atteint{detail}", 429)
        raise SportmonksError(f"HTTP {st} sur {path}{detail}", st)

    @staticmethod
    def _raise_or_payload(env: dict) -> dict:
        err = env.get("error")
        if err:
            raise PlanRestricted(f"HTTP 403 (cache du jour) : hors de l'offre ({err.get('message', '')})", 403)
        return env["payload"]

    def get_all(self, path: str, params: dict[str, Any] | None = None, ttl: float | None = None,
                max_pages: int = 5) -> tuple[list[dict], bool]:
        """Toutes les pages (``pagination.has_more``), au plus ``max_pages``. Renvoie (éléments, tronqué)."""
        params = dict(params or {})
        out: list[dict] = []
        page = 1
        while True:
            body = self.get(path, params | ({"page": page} if page > 1 else {}), ttl)
            data = body.get("data") if isinstance(body, dict) else None
            if isinstance(data, list):
                out += data
            elif isinstance(data, dict):
                out.append(data)
            more = bool((body.get("pagination") or {}).get("has_more")) if isinstance(body, dict) else False
            if not more:
                return out, False
            if page >= max_pages:
                return out, True
            page += 1


# ---------------------------------------------------------------------------- parsing
def _utc_iso(fx: dict) -> str | None:
    ts = _int(fx.get("starting_at_timestamp"))
    if ts is not None:
        return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = fx.get("starting_at")
    if not s:
        return None
    dt = datetime.fromisoformat(str(s).replace("Z", "+00:00").replace(" ", "T"))
    dt = dt if dt.tzinfo else dt.replace(tzinfo=UTC)  # starting_at est en UTC sans paramètre timezone
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _state(fx: dict) -> str | None:
    st = fx.get("state")
    if isinstance(st, dict):
        return st.get("developer_name") or st.get("state") or st.get("short_name") or st.get("name")
    return None if fx.get("state_id") is None else f"state_id={fx.get('state_id')}"


def _sides(fx: dict) -> tuple[dict, dict]:
    """(domicile, extérieur) d'après ``participants[].meta.location`` ; repli sur « A vs B » du champ ``name``."""
    parts = [p for p in (fx.get("participants") or []) if isinstance(p, dict)]
    loc = {str((p.get("meta") or {}).get("location") or "").lower(): p for p in parts}
    if "home" in loc and "away" in loc:
        return loc["home"], loc["away"]
    name = str(fx.get("name") or "")
    if " vs " in name and len(parts) == 2:
        h, a = name.split(" vs ", 1)
        by_name = {p.get("name"): p for p in parts}
        if h in by_name and a in by_name and h != a:
            return by_name[h], by_name[a]
    return {}, {}


def parse_fixture(fx: dict, by_id: dict[int, str] | None = None) -> dict[str, Any]:
    """Match Sportmonks (avec includes) -> dict à plat ; ``league`` = code foot-picks ou None (autre ligue)."""
    by_id = by_id if by_id is not None else {v: k for k, v in league_ids().items()}
    home, away = _sides(fx)
    ko = _utc_iso(fx)
    lineup = []
    for p in fx.get("lineups") or []:
        t = _int(p.get("type_id"))
        if t not in (STARTER, BENCH) or _int(p.get("player_id")) is None:
            continue
        lineup.append({"team_id": _int(p.get("team_id")), "player_id": _int(p.get("player_id")),
                       "player_name": p.get("player_name") or (p.get("player") or {}).get("display_name"),
                       "starter": int(t == STARTER)})
    sidelined = []
    for s in fx.get("sidelined") or []:
        pl = s.get("player") or {}
        sidelined.append({"team_id": _int(s.get("participant_id")), "player_id": _int(s.get("player_id")),
                          "player_name": pl.get("display_name") or pl.get("name"),
                          "category": (s.get("sideline") or {}).get("category")})
    return {
        "fixture_id": _int(fx.get("id")), "league_id": _int(fx.get("league_id")),
        "league": by_id.get(_int(fx.get("league_id"))), "kickoff_utc": ko,
        "date_london": (datetime.fromisoformat(ko).astimezone(LONDON).strftime("%Y-%m-%d")
                        if ko else None),
        "state": _state(fx),
        "home_id": _int(home.get("id")), "home_name": home.get("name"),
        "away_id": _int(away.get("id")), "away_name": away.get("name"),
        "lineup": lineup, "sidelined": sidelined,
    }


def store_fixtures(client: SportmonksClient, fixtures: Iterable[dict]) -> int:
    """Matchs et compos en base (``client.con``) : l'historique sert aux « titulaires habituels »."""
    con, now = client.con, client.clock().isoformat(timespec="seconds")
    n = 0
    for f in fixtures:
        if f.get("fixture_id") is None:
            continue
        con.execute(
            "INSERT INTO sm_fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(fixture_id) DO UPDATE SET "
            "league_id=excluded.league_id, league=excluded.league, kickoff_utc=excluded.kickoff_utc, "
            "date_london=excluded.date_london, state=excluded.state, home_id=excluded.home_id, "
            "home_name=excluded.home_name, away_id=excluded.away_id, away_name=excluded.away_name, "
            "n_lineup=max(sm_fixtures.n_lineup, excluded.n_lineup), updated_at=excluded.updated_at",
            (f["fixture_id"], f["league_id"], f["league"], f["kickoff_utc"], f["date_london"], f["state"],
             f["home_id"], f["home_name"], f["away_id"], f["away_name"], len(f["lineup"]), now))
        if f["lineup"]:  # une compo publiée remplace la précédente ; une liste vide ne l'efface jamais
            con.execute("DELETE FROM sm_lineups WHERE fixture_id = ?", (f["fixture_id"],))
            con.executemany("INSERT OR REPLACE INTO sm_lineups VALUES (?,?,?,?,?)",
                            [(f["fixture_id"], p["team_id"], p["player_id"], p["player_name"], p["starter"])
                             for p in f["lineup"] if p["team_id"] is not None])
        n += 1
    con.commit()
    return n


# ---------------------------------------------------------------------------- fonctions
def accessible_leagues(client: SportmonksClient, ttl: float | None = None) -> dict[int, str]:
    """{id: nom} des ligues que l'offre couvre (``GET /leagues``), en cache 24 h (elles tournent)."""
    if ttl is None:
        ttl = float(cfg(client.config).get("leagues_ttl_hours", 24)) * 3600
    items, _cut = client.get_all("leagues", {"per_page": 50}, ttl=ttl, max_pages=10)
    return {int(x["id"]): str(x.get("name") or x["id"]) for x in items if _int(x.get("id")) is not None}


def accessible_codes(client: SportmonksClient, ttl: float | None = None) -> set[str]:
    """Codes foot-picks (EPL, BUN…) couverts aujourd'hui par l'offre."""
    ids = accessible_leagues(client, ttl)
    return {code for code, lid in league_ids(client.config).items() if lid in ids}


def fixtures_for_date(client: SportmonksClient, date: str, includes: str | None = None,
                      leagues: Iterable[int] | None = None, ttl: float | None = None, max_pages: int = 4,
                      store: bool = True) -> list[dict]:
    """Matchs d'un jour (UTC) avec ``participants;lineups;sidelined;state``, éventuellement filtrés par ligue."""
    c = cfg(client.config)
    if ttl is None:
        ttl = float(c.get("fixtures_ttl_minutes", 10)) * 60
    params: dict[str, Any] = {"include": includes or c.get("includes", FIXTURE_INCLUDES), "per_page": 50}
    ids = sorted({int(x) for x in leagues or []})
    if ids:
        params["filters"] = "fixtureLeagues:" + ",".join(map(str, ids))
    items, _cut = client.get_all(f"fixtures/date/{date}", params, ttl=ttl, max_pages=max_pages)
    by_id = {v: k for k, v in league_ids(client.config).items()}
    out = [parse_fixture(fx, by_id) for fx in items]
    if store:
        store_fixtures(client, out)
    return out


def lineups_for_fixture(client: SportmonksClient, fixture_id: int, ttl: float = 600, store: bool = True) -> dict:
    """Compo d'un match (``GET /fixtures/{id}?include=participants;lineups;state``)."""
    body = client.get(f"fixtures/{int(fixture_id)}", {"include": "participants;lineups;state"}, ttl)
    f = parse_fixture((body or {}).get("data") or {}, {v: k for k, v in league_ids(client.config).items()})
    if store:
        store_fixtures(client, [f])
    return f


# ---------------------------------------------------------------------------- appariement
def safe_fixture_for(pick: dict[str, Any], fixtures: list[dict], candidates: list[str],
                     aliases_csv: Path = ALIASES_CSV) -> tuple[dict | None, str]:
    """Match Sportmonks d'une proposition, avec les règles SÛRES (objection 18) :
    noms -> canonique par ``resolve_names`` (alias figés, nom identique, alias API-Football, ``best_match_safe``,
    injectivité) ; les deux noms doivent être identiques au canonique ou couverts par un alias VÉRIFIÉ ; une
    équipe ne joue qu'une fois ce jour-là ; même affiche à la même date (Londres) que la proposition."""
    from footpicks.data.odds_api import resolve_names  # même procédure que The Odds API

    league = str(pick["league"])
    day = str(pick.get("decision_date") or str(pick["match_id"]).split("_")[1])[:10]
    fx = [f for f in fixtures if f.get("league") == league and f.get("home_name") and f.get("away_name")]
    if not fx:
        return None, "match absent des données Sportmonks du jour"
    names = sorted({f["home_name"] for f in fx} | {f["away_name"] for f in fx})
    mapping, _unres = resolve_names(names, league, candidates, aliases_csv, source=PROVIDER)
    verified = verified_map(read_aliases(aliases_csv), sources=SAFE_SOURCES)
    played = Counter()
    for f in fx:
        for side in ("home", "away"):
            t = mapping.get(f[f"{side}_name"])
            if t:
                played[(t, f["date_london"])] += 1
    hits = [f for f in fx if f["date_london"] == day and mapping.get(f["home_name"]) == pick["home_team"]
            and mapping.get(f["away_name"]) == pick["away_team"]]
    if len(hits) != 1:
        return None, ("match non trouvé sur Sportmonks (noms non appariés ou date différente)" if not hits
                      else "plusieurs matchs Sportmonks pour cette affiche")
    f = hits[0]
    for side in ("home", "away"):
        if played[(pick[f"{side}_team"], day)] > 1:
            return None, f"{pick[f'{side}_team']} apparaît deux fois le {day} (appariement refusé)"
        if not mapping_is_safe(league, f[f"{side}_name"], pick[f"{side}_team"], verified):
            return None, (f"alias Sportmonks non vérifié : {f[f'{side}_name']!r} -> {pick[f'{side}_team']!r} "
                          "(python -m footpicks aliases --review --source sportmonks)")
    return f, "ok"


# ---------------------------------------------------------------------------- titulaires habituels
@dataclass
class LineupInfo:
    known: bool
    text: str
    absent: list[str] = field(default_factory=list)
    source: str = "Sportmonks"


def usual_starters(con: sqlite3.Connection, team_id: int, before_utc: str, last_n: int = 5,
                   min_share: float = 0.6, min_history: int = 3) -> list[tuple[int, str]] | None:
    """Titulaires habituels d'une équipe : titulaires dans au moins ``min_share`` (60 %) des ``last_n`` (5)
    derniers matchs dont la compo est EN CACHE (``sm_lineups``), avant ``before_utc``.
    None si moins de ``min_history`` compos passées en cache (pas d'avis)."""
    rows = con.execute(
        "SELECT f.fixture_id FROM sm_fixtures f WHERE f.kickoff_utc < ? AND EXISTS (SELECT 1 FROM sm_lineups l "
        "WHERE l.fixture_id = f.fixture_id AND l.team_id = ? AND l.starter = 1) "
        "ORDER BY f.kickoff_utc DESC LIMIT ?", (before_utc, int(team_id), int(last_n))).fetchall()
    ids = [r[0] for r in rows]
    if len(ids) < max(1, int(min_history)):
        return None
    need = math.ceil(float(min_share) * len(ids) - 1e-9)
    cnt = con.execute(
        f"SELECT player_id, MAX(player_name), COUNT(*) FROM sm_lineups WHERE team_id = ? AND starter = 1 "
        f"AND fixture_id IN ({', '.join('?' * len(ids))}) GROUP BY player_id HAVING COUNT(*) >= ? "
        "ORDER BY COUNT(*) DESC, MAX(player_name)", (int(team_id), *ids, need)).fetchall()
    return [(int(p), str(n or p)) for p, n, _c in cnt]


def lineup_report(con: sqlite3.Connection, f: dict, pick: dict[str, Any] | None = None,
                  config: dict | None = None) -> LineupInfo:
    """Texte « compo » d'un match Sportmonks : publiée ou non, et titulaires habituels ABSENTS du XI officiel.
    N'influence JAMAIS les probabilités du modèle (affichage et avertissement seulement)."""
    lc = ((config or load_config()).get("lineups") or {})
    starters = {p["player_id"] for p in f["lineup"] if p["starter"]}
    if len(starters) < 2:
        return LineupInfo(False, "pas encore publiée (Sportmonks)")
    bench = {p["player_id"] for p in f["lineup"] if not p["starter"]}
    names = {p["player_id"]: p["player_name"] for p in f["lineup"] if p.get("player_name")}  # nom le plus récent
    parts, absent, any_history = [], [], False
    for side in ("home", "away"):
        tid = f.get(f"{side}_id")
        if tid is None:
            continue
        usual = usual_starters(con, tid, f["kickoff_utc"] or "9999", int(lc.get("key_player_last_n", 5)),
                               float(lc.get("key_player_min_share", 0.6)), int(lc.get("key_player_min_history", 3)))
        if usual is None:
            continue
        any_history = True
        miss = [f"{names.get(pid, n)} (remplaçant)" if pid in bench else names.get(pid, n)
                for pid, n in usual if pid not in starters]
        if miss:
            team = (pick or {}).get(f"{side}_team") or f.get(f"{side}_name")
            parts.append(f"{team} : {', '.join(miss[:5])}")
            absent += miss
    if not any_history:
        return LineupInfo(True, "connue (Sportmonks) · compo officielle publiée")
    if not absent:
        return LineupInfo(True, "connue (Sportmonks) · compo officielle publiée, aucun titulaire habituel absent")
    return LineupInfo(True, "connue (Sportmonks) · titulaires habituels absents : " + " ; ".join(parts), absent)


# ---------------------------------------------------------------------------- test manuel
def smoke_test(client: SportmonksClient, day: str | None = None) -> list[str]:
    """``sportmonks-test`` : 1 à 2 appels (/leagues, matchs du jour). Affiche UNIQUEMENT : statut HTTP, ligues
    accessibles, nombre de matchs et présence ou non de compos. Jamais le jeton."""
    if not client.has_token:
        return [f"{KEY_NAME} absent : aucun appel (mode dégradé ; compos via API-Football ou « inconnue »)."]
    day = day or usage.utc_day(client.clock())
    lines: list[str] = []
    try:
        leagues = accessible_leagues(client, ttl=0)
        lines.append(f"/leagues : HTTP {client.last_status}")
        lines.append(f"Ligues accessibles ({len(leagues)}) : "
                     + (", ".join(f"{n} ({i})" for i, n in sorted(leagues.items())) or "aucune"))
        mine = sorted(c for c, i in league_ids(client.config).items() if i in leagues)
        lines.append("Couverture foot-picks : " + (", ".join(mine) or "aucun des 5 championnats"))
    except (SportmonksError, BudgetExceeded) as exc:
        lines.append(f"/leagues : {client._scrub(str(exc))}")
        return lines + [_quota_line(client)]
    try:
        fx, cut = client.get_all(f"fixtures/date/{day}", {"include": cfg(client.config).get("includes", FIXTURE_INCLUDES),
                                                          "per_page": 50}, ttl=0, max_pages=1)
        parsed = [parse_fixture(x, {v: k for k, v in league_ids(client.config).items()}) for x in fx]
        store_fixtures(client, parsed)
        n_lu = sum(1 for f in parsed if any(p["starter"] for p in f["lineup"]))
        lines.append(f"Matchs du {day} (UTC) : HTTP {client.last_status} ; {len(parsed)}{'+' if cut else ''} "
                     f"match(s) ; compos publiées : {'oui' if n_lu else 'non'} ({n_lu} match(s))")
    except (SportmonksError, BudgetExceeded) as exc:
        lines.append(f"Matchs du {day} : {client._scrub(str(exc))}")
    return lines + [_quota_line(client)]


def _quota_line(client: SportmonksClient) -> str:
    rl = client.last_rate_limit or {}
    api = f" ; restant d'après l'API : {rl['remaining']} ({rl.get('entity')})" if rl else ""
    return (f"Quota local : {client.used_last_hour()} appel(s) sur 60 min (budget {client.hourly_budget}/h), "
            f"{client.used_today()} aujourd'hui{api}")


def backfill(client: SportmonksClient, days: int) -> int:
    """Compos des ``days`` derniers jours (1 appel par jour et par page, ligues couvertes seulement) :
    alimente les « titulaires habituels ». Arrêt propre au budget."""
    codes = accessible_codes(client)
    ids = [league_ids(client.config)[c] for c in sorted(codes)]
    if not ids:
        return 0
    n = 0
    today = client.clock().date()
    for k in range(1, int(days) + 1):
        d = (today - timedelta(days=k)).isoformat()
        try:
            n += len(fixtures_for_date(client, d, leagues=ids, ttl=None))
        except BudgetExceeded as exc:
            log.warning("%s", exc)
            break
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sportmonks : test et historique des compos (lecture seule)")
    ap.add_argument("--test", action="store_true", help="1 à 2 appels : /leagues et matchs du jour")
    ap.add_argument("--backfill", type=int, default=0, help="compos des N derniers jours (titulaires habituels)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction()
    from footpicks.picks import state

    client = SportmonksClient(db_path=state.state_path())
    if a.test or not a.backfill:
        print("\n".join(smoke_test(client)))
    if a.backfill:
        try:
            print(f"{backfill(client, a.backfill)} match(s) relus.")
        except (MissingKeyError, SportmonksError) as exc:
            print(client._scrub(str(exc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
