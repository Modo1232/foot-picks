"""Client The Odds API v4 : relevés horodatés des cotes du jour (pour la CLV en direct).

    PYTHONPATH=src python -m footpicks.data.odds_api --snapshot [--leagues EPL L1] [--dry-run]

- Endpoint : GET https://api.the-odds-api.com/v4/sports/{sport}/odds
  `regions=fr`, `markets=h2h,totals`, `bookmakers=winamax_fr,betclic_fr,pinnacle`, `oddsFormat=decimal`.
- Coût (doc v4) : nombre de marchés × nombre de régions ; si `bookmakers` est fourni, il prime sur `regions`
  et chaque groupe de 10 bookmakers compte pour 1 région. Une réponse sans événement ne coûte rien.
  Le coût est calculé AVANT l'appel, et l'appel est refusé s'il ferait dépasser `odds_api.monthly_budget`.
- En-têtes lus : `x-requests-remaining`, `x-requests-used`, `x-requests-last` (table `api_usage`).
- Chaque cote est stockée dans `odds_snapshots` avec l'heure du relevé (UTC) et le `match_id` apparié.
- Sans clé ODDS_API_KEY : message clair, aucun appel, pas d'exception.
Ce module ne fait que LIRE des cotes : il ne place aucun pari et ne se connecte à aucun compte.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sqlite3
import sys
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from footpicks.config import load_config, path_of
from footpicks.data import usage
from footpicks.data.leagues import CURRENT_SEASON, LEAGUES
from footpicks.data.team_names import ALIASES_CSV, Alias, normalize, read_aliases, write_aliases
from footpicks.data.usage import BudgetExceeded
from footpicks.secrets import get_key, mask

log = logging.getLogger("footpicks.data.odds_api")

BASE_URL = "https://api.the-odds-api.com/v4"
PROVIDER = "odds_api"
KEY_NAME = "ODDS_API_KEY"
LONDON = ZoneInfo("Europe/London")
DEFAULT_SPORTS = {"EPL": "soccer_epl", "L1": "soccer_france_ligue_one", "LIGA": "soccer_spain_la_liga",
                  "BUN": "soccer_germany_bundesliga", "SA": "soccer_italy_serie_a"}

SNAPSHOTS_DDL = """CREATE TABLE IF NOT EXISTS odds_snapshots (
  snapshot_utc TEXT NOT NULL,      -- heure du relevé (UTC, ISO)
  league TEXT, sport_key TEXT, event_id TEXT, commence_utc TEXT,
  home_name TEXT, away_name TEXT,  -- noms The Odds API
  home_team TEXT, away_team TEXT,  -- noms canoniques (football-data)
  match_id TEXT,                   -- f"{league}_{date}_{home}_{away}" (date = jour à Londres)
  bookmaker TEXT NOT NULL, bookmaker_update_utc TEXT,
  market TEXT NOT NULL, selection TEXT NOT NULL, point REAL, odds REAL NOT NULL,
  PRIMARY KEY(snapshot_utc, event_id, bookmaker, market, selection, point))"""
SNAPSHOTS_IDX = [
    "CREATE INDEX IF NOT EXISTS idx_odds_snap_mid ON odds_snapshots(match_id)",
    "CREATE INDEX IF NOT EXISTS idx_odds_snap_time ON odds_snapshots(snapshot_utc)",
]


class OddsApiError(RuntimeError):
    pass


def cfg() -> dict:
    return load_config().get("odds_api", {}) or {}


def request_cost(markets: Iterable[str], regions: Iterable[str] | None = None,
                 bookmakers: Iterable[str] | None = None) -> int:
    """Crédits consommés par un appel /odds (doc v4) : marchés × régions ; `bookmakers` prime sur
    `regions`, chaque groupe de 10 bookmakers = 1 région."""
    n_markets = len([m for m in markets if m])
    books = [b for b in (bookmakers or []) if b]
    n_regions = math.ceil(len(books) / 10) if books else len([r for r in (regions or []) if r])
    if n_markets == 0 or n_regions == 0:
        raise ValueError("au moins un marché et une région (ou un bookmaker) sont requis")
    return n_markets * n_regions


# ---------------------------------------------------------------------------- client
class OddsApiClient:
    def __init__(
        self,
        db_path: Path | str | None = None,
        cache_dir: Path | None = None,
        session: Any = None,
        monthly_budget: int | None = None,
        clock: Callable[[], datetime] | None = None,
        key: str | None = None,
    ) -> None:
        c = cfg()
        self.db_path = Path(db_path or path_of("db"))
        self.cache_dir = Path(cache_dir or path_of("raw") / "odds_api")
        self.session = session or requests.Session()
        self.monthly_budget = int(monthly_budget if monthly_budget is not None else c.get("monthly_budget", 450))
        self.clock = clock or usage.utc_now
        self.key = key if key is not None else get_key(KEY_NAME, required=False)
        self.con = usage.connect(self.db_path)
        self.con.execute(SNAPSHOTS_DDL)
        for ddl in SNAPSHOTS_IDX:
            self.con.execute(ddl)
        self.con.commit()
        self.credits_spent = 0

    @property
    def has_key(self) -> bool:
        return bool(self.key)

    def used_this_month(self) -> int:
        return usage.used_this_month(self.con, PROVIDER, self.clock())

    def check_budget(self, cost: int) -> None:
        used = self.used_this_month()
        if used + cost > self.monthly_budget:
            raise BudgetExceeded(
                f"The Odds API : appel refusé (coût {cost} crédits, déjà {used} ce mois, "
                f"budget {self.monthly_budget}).")

    def _get(self, path: str, params: dict[str, Any], cost: int) -> tuple[Any, dict]:
        if not self.has_key:
            raise OddsApiError(f"clé {KEY_NAME} absente")
        if cost:
            self.check_budget(cost)
        url = f"{BASE_URL}/{path}"
        log.info("GET %s %s (coût prévu %d, clé %s)", path, params, cost, mask(self.key))
        try:
            resp = self.session.get(url, params=params | {"apiKey": self.key}, timeout=60)
        except requests.RequestException as exc:
            # ne jamais laisser l'URL (qui contient la clé) remonter dans les journaux
            raise OddsApiError(f"réseau : {type(exc).__name__}") from None
        h = {k.lower(): v for k, v in (resp.headers or {}).items()}
        last = _int(h.get("x-requests-last"))
        usage.record(self.con, PROVIDER, credits=last if last is not None else cost, now=self.clock(),
                     header_remaining=_int(h.get("x-requests-remaining")),
                     header_used=_int(h.get("x-requests-used")), count=True)
        self.credits_spent += last if last is not None else cost
        if resp.status_code == 401:
            raise OddsApiError("HTTP 401 : clé refusée par The Odds API")
        if resp.status_code == 422:
            raise OddsApiError(f"HTTP 422 : paramètre refusé ({_safe_text(resp)})")
        if resp.status_code == 429:
            raise OddsApiError("HTTP 429 : quota ou débit dépassé")
        if resp.status_code != 200:
            raise OddsApiError(f"HTTP {resp.status_code}")
        return resp.json(), h

    def _cache(self, name: str, payload: Any) -> Path:
        p = self.cache_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return p

    def odds(self, sport: str, markets: list[str] | None = None, regions: list[str] | None = None,
             bookmakers: list[str] | None = None) -> list[dict]:
        c = cfg()
        markets = markets or list(c.get("markets", ["h2h", "totals"]))
        regions = regions or list(c.get("regions", ["fr"]))
        bookmakers = bookmakers if bookmakers is not None else list(c.get("bookmakers", []))
        cost = request_cost(markets, regions, bookmakers)
        params: dict[str, Any] = {"markets": ",".join(markets), "oddsFormat": "decimal", "dateFormat": "iso"}
        if bookmakers:
            params["bookmakers"] = ",".join(bookmakers)
        else:
            params["regions"] = ",".join(regions)
        data, _h = self._get(f"sports/{sport}/odds", params, cost)
        stamp = self.clock().strftime("%Y%m%dT%H%M%SZ")
        self._cache(f"{sport}/{stamp}.json", data)
        return data


def _int(x: Any) -> int | None:
    try:
        return None if x is None or x == "" else int(float(x))
    except (TypeError, ValueError):
        return None


def _safe_text(resp: Any) -> str:
    try:
        msg = str(resp.json().get("message", ""))[:200]
    except Exception:  # noqa: BLE001
        msg = ""
    return re.sub(r"apiKey=[^&\s]+", "apiKey=…", msg)


# ---------------------------------------------------------------------------- appariement des noms
def canonical_names(con: sqlite3.Connection, league: str, season: str = CURRENT_SEASON) -> list[str]:
    try:
        rows = con.execute("SELECT home_team FROM matches WHERE league=? AND season=? UNION "
                           "SELECT away_team FROM matches WHERE league=? AND season=?",
                           (league, season, league, season)).fetchall()
    except sqlite3.OperationalError:
        return []
    return sorted(r[0] for r in rows)


def resolve_names(names: Iterable[str], league: str, candidates: list[str], aliases_csv: Path = ALIASES_CSV,
                  source: str = PROVIDER, cutoff: float = 0.6) -> tuple[dict[str, str], list[str]]:
    """Noms The Odds API -> noms canoniques : alias figés, puis normalisation, puis difflib (championnat).

    Les nouveaux alias sont ajoutés à team_aliases.csv avec `verified=0`. Les alias d'API-Football du même
    championnat servent aussi (les deux sources utilisent souvent les mêmes intitulés longs).
    """
    import difflib

    frozen = read_aliases(aliases_csv)
    by_src = {(a.league, a.source_name): a.canonical for a in frozen if a.source == source}
    other = {(a.league, a.source_name): a.canonical for a in frozen if a.source in ("api_football", "understat")}
    norm = {normalize(c): c for c in candidates}
    out: dict[str, str] = {}
    unresolved: list[str] = []
    new: list[Alias] = []
    for n in sorted(set(names)):
        cand = by_src.get((league, n))
        method = "frozen"
        if cand is None and n in candidates:
            cand, method = n, "exact"
        if cand is None and (league, n) in other:
            cand, method = other[(league, n)], "other_source"
        if cand is None:
            cand, method = norm.get(normalize(n)), "normalized"
        if cand is None:
            m = difflib.get_close_matches(normalize(n), list(norm), n=2, cutoff=cutoff)
            if len(m) == 1 or (len(m) == 2 and difflib.SequenceMatcher(None, normalize(n), m[0]).ratio()
                               - difflib.SequenceMatcher(None, normalize(n), m[1]).ratio() > 0.1):
                cand, method = norm[m[0]], "fuzzy"
        if cand is None or (candidates and cand not in candidates):
            unresolved.append(n)
            continue
        out[n] = cand
        if method != "frozen" and n != cand:
            new.append(Alias(source, league, n, cand, method, False))
    if new:
        for a in new:
            log.warning("alias odds_api proposé (à vérifier) : %s %r -> %r [%s]", league, a.source_name,
                        a.canonical, a.method)
        write_aliases(frozen + new, aliases_csv)
    if unresolved:
        log.error("noms The Odds API non appariés (%s) : %s", league, unresolved)
    return out, unresolved


# ---------------------------------------------------------------------------- relevés
def london_date(iso_utc: str) -> str:
    return datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(LONDON).strftime("%Y-%m-%d")


def parse_odds(events: list[dict], league: str, snapshot_utc: str, names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for ev in events:
        hn, an = ev.get("home_team"), ev.get("away_team")
        ht, at = names.get(hn), names.get(an)
        commence = ev.get("commence_time")
        mid = (f"{league}_{london_date(commence)}_{ht}_{at}".replace(" ", "_") if ht and at and commence else None)
        for bk in ev.get("bookmakers") or []:
            for mk in bk.get("markets") or []:
                for oc in mk.get("outcomes") or []:
                    name = oc.get("name")
                    if mk.get("key") == "h2h":
                        sel = "H" if name == hn else "A" if name == an else "D" if name == "Draw" else name
                    else:
                        sel = name  # Over / Under
                    price = oc.get("price")
                    if price is None:
                        continue
                    rows.append({
                        "snapshot_utc": snapshot_utc, "league": league, "sport_key": ev.get("sport_key"),
                        "event_id": ev.get("id"), "commence_utc": commence, "home_name": hn, "away_name": an,
                        "home_team": ht, "away_team": at, "match_id": mid, "bookmaker": bk.get("key"),
                        "bookmaker_update_utc": mk.get("last_update") or bk.get("last_update"),
                        "market": mk.get("key"), "selection": sel,
                        "point": float(oc["point"]) if oc.get("point") is not None else None,
                        "odds": float(price),
                    })
    return pd.DataFrame(rows)


def store_snapshots(con: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    cols = list(df.columns)
    con.executemany(
        f"INSERT OR REPLACE INTO odds_snapshots ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [tuple(None if (isinstance(v, float) and math.isnan(v)) else v for v in r)
         for r in df.itertuples(index=False, name=None)])
    con.commit()
    return len(df)


def snapshot(client: OddsApiClient, leagues: Iterable[str] | None = None, dry_run: bool = False) -> dict:
    """Un relevé des cotes pour chaque championnat. Renvoie un résumé ; ne lève pas sans clé."""
    c = cfg()
    sports = dict(c.get("sports") or DEFAULT_SPORTS)
    leagues = list(leagues or LEAGUES)
    cost_each = request_cost(c.get("markets", ["h2h", "totals"]), c.get("regions", ["fr"]), c.get("bookmakers"))
    rep: dict[str, Any] = {"planned_cost": cost_each * len(leagues), "used_before": client.used_this_month(),
                           "budget": client.monthly_budget, "rows": 0, "leagues": {}, "unresolved": {}}
    if not client.has_key:
        rep["message"] = (f"Clé {KEY_NAME} absente : aucun relevé de cotes. Ajoutez `{KEY_NAME}=...` dans .env "
                          "(clé gratuite : https://the-odds-api.com).")
        log.warning("%s", rep["message"])
        return rep
    if dry_run:
        rep["message"] = "simulation : aucun appel"
        return rep
    for lg in leagues:
        try:
            events = client.odds(sports[lg])
        except BudgetExceeded as exc:
            rep["message"] = str(exc)
            log.warning("%s", exc)
            break
        except OddsApiError as exc:
            rep["leagues"][lg] = f"erreur : {exc}"
            log.error("%s : %s", lg, exc)
            continue
        snap = client.clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        names_in = {ev.get("home_team") for ev in events} | {ev.get("away_team") for ev in events}
        names, unresolved = resolve_names([n for n in names_in if n], lg, canonical_names(client.con, lg))
        if unresolved:
            rep["unresolved"][lg] = unresolved
        n = store_snapshots(client.con, parse_odds(events, lg, snap, names))
        rep["leagues"][lg] = f"{len(events)} matchs, {n} cotes"
        rep["rows"] += n
    rep["used_after"] = client.used_this_month()
    rep["credits_spent"] = client.credits_spent
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The Odds API : relevé horodaté des cotes (lecture seule)")
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--leagues", nargs="*", choices=LEAGUES)
    ap.add_argument("--dry-run", action="store_true", help="calcule le coût sans appeler l'API")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    client = OddsApiClient()
    rep = snapshot(client, args.leagues, dry_run=args.dry_run or not args.snapshot)
    print(f"coût prévu : {rep['planned_cost']} crédits ; utilisés ce mois : {rep['used_before']}/{rep['budget']}")
    if rep.get("message"):
        print(rep["message"])
    for lg, s in rep["leagues"].items():
        print(f"  {lg} : {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
