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
from footpicks.data.team_names import (
    ALIASES_CSV,
    Alias,
    best_match_safe,
    mapping_is_safe,
    normalize,
    read_aliases,
    verified_map,
    write_aliases,
)
from footpicks.data.usage import BudgetExceeded
from footpicks.secrets import get_key, install_log_redaction, mask

log = logging.getLogger("footpicks.data.odds_api")
install_log_redaction()  # objection 20 : jamais l'URL ?apiKey=… d'urllib3 dans un journal, même en DEBUG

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
        usage_db: Path | str | None = None,
    ) -> None:
        c = cfg()
        # compteur unique (objection 21) : state.sqlite, sauf base explicite (tests, mode live = même base)
        self.usage_db = Path(usage_db or db_path or usage.counter_path())
        self.db_path = Path(db_path or path_of("db"))
        self.cache_dir = Path(cache_dir or path_of("raw") / "odds_api")
        self.session = session or requests.Session()
        self.monthly_budget = int(monthly_budget if monthly_budget is not None else c.get("monthly_budget", 450))
        self.clock = clock or usage.utc_now
        self.key = key if key is not None else get_key(KEY_NAME, required=False)
        self.ucon = usage.connect(self.usage_db)
        self.con = usage.connect(self.db_path)
        self.con.execute(SNAPSHOTS_DDL)
        for ddl in SNAPSHOTS_IDX:
            self.con.execute(ddl)
        self.con.commit()
        self.credits_spent = 0
        self.aliases_csv = ALIASES_CSV

    @property
    def has_key(self) -> bool:
        return bool(self.key)

    def used_this_month(self) -> int:
        return usage.used_this_month(self.ucon, PROVIDER, self.clock())

    def check_budget(self, cost: int, con: sqlite3.Connection | None = None) -> None:
        used = usage.used_this_month(con or self.ucon, PROVIDER, self.clock())
        if used + cost > self.monthly_budget:
            raise BudgetExceeded(
                f"The Odds API : appel refusé (coût {cost} crédits, déjà {used} ce mois, "
                f"budget {self.monthly_budget}).")

    def _get(self, path: str, params: dict[str, Any], cost: int) -> tuple[Any, dict]:
        if not self.has_key:
            raise OddsApiError(f"clé {KEY_NAME} absente")
        # vérification + coût prévu enregistrés ensemble sous verrou, AVANT l'appel (objection 21)
        usage.reserve(self.ucon, PROVIDER, cost, lambda con: self.check_budget(cost, con), now=self.clock())
        self.credits_spent += cost
        url = f"{BASE_URL}/{path}"
        log.info("GET %s %s (coût prévu %d, clé %s)", path, params, cost, mask(self.key))
        try:
            resp = self.session.get(url, params=params | {"apiKey": self.key}, timeout=60)
        except requests.RequestException as exc:
            # ne jamais laisser l'URL (qui contient la clé) remonter dans les journaux ; coût prévu gardé
            raise OddsApiError(f"réseau : {type(exc).__name__}") from None
        h = {k.lower(): v for k, v in (resp.headers or {}).items()}
        last = _int(h.get("x-requests-last"))
        usage.adjust(self.ucon, PROVIDER, cost, last, header_remaining=_int(h.get("x-requests-remaining")),
                     header_used=_int(h.get("x-requests-used")), now=self.clock())
        if last is not None:
            self.credits_spent += last - cost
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
    """Noms The Odds API -> noms canoniques : alias figés, nom identique, alias d'API-Football, puis
    appariement SÛR (``best_match_safe`` : jamais sur un toponyme partagé seul, objection 18).

    * Les nouveaux alias sont ajoutés à team_aliases.csv avec ``verified=0`` (sauf recopie d'un alias
      API-Football déjà vérifié) : ils servent au STOCKAGE des relevés, JAMAIS à une proposition
      (``today`` exige un nom identique ou un alias vérifié, voir ``mapping_is_safe``) ; ils sont listés
      par ``python -m footpicks aliases --review``.
    * Injectivité : si deux noms donnent la même équipe, seul un appariement sûr (identique ou vérifié)
      est gardé ; sinon aucun des deux (erreur journalisée, noms rendus « non appariés »).
    """
    frozen = read_aliases(aliases_csv)
    by_src = {(a.league, a.source_name): a for a in frozen if a.source == source}
    # API-Football (relu à la main) prime sur Understat (jamais vérifié) pour un même nom
    other = {(a.league, a.source_name): a for a in frozen if a.source == "understat"}
    other |= {(a.league, a.source_name): a for a in frozen if a.source == "api_football"}
    verified = verified_map(frozen)
    norm = {normalize(c): c for c in candidates}
    out: dict[str, str] = {}
    unresolved: list[str] = []
    new: dict[str, Alias] = {}
    for n in sorted(set(names)):
        a = by_src.get((league, n))
        if a is not None:
            cand, method = a.canonical, "frozen"
        elif n in candidates:
            cand, method = n, "exact"
        elif (league, n) in other:
            cand, method = other[(league, n)].canonical, "other_source"
        else:
            cand, method = best_match_safe(n, norm, cutoff)
        if cand is None or (candidates and cand not in candidates):
            unresolved.append(n)
            continue
        out[n] = cand
        if method not in ("frozen", "exact") and n != cand:
            o = other.get((league, n))
            ok = method == "other_source" and o is not None and o.verified and o.source == "api_football"
            new[n] = Alias(source, league, n, cand, method, ok)
    # injectivité : deux noms ne peuvent pas donner la même équipe
    inv: dict[str, list[str]] = {}
    for n, c in out.items():
        inv.setdefault(c, []).append(n)
    for c, ns in inv.items():
        if len(ns) < 2:
            continue
        safe = [n for n in ns if n == c or verified.get((league, n)) == c]
        keep = safe[0] if len(safe) == 1 else None
        log.error("appariement non injectif (%s) : %s -> %r ; gardé : %r", league, ns, c, keep)
        for n in ns:
            if n != keep:
                out.pop(n, None)
                new.pop(n, None)
                unresolved.append(n)
    if new:
        for a in new.values():
            log.warning("alias %s proposé (%s, à vérifier : python -m footpicks aliases --review) : "
                        "%s %r -> %r [%s]", source, "vérifié par API-Football" if a.verified else "NON utilisé pour une "
                        "proposition tant qu'il n'est pas vérifié", league, a.source_name, a.canonical, a.method)
        write_aliases(frozen + list(new.values()), aliases_csv)
    if unresolved:
        log.error("noms The Odds API non appariés (%s) : %s", league, sorted(unresolved))
    return out, sorted(unresolved)


def safe_events(rows: pd.DataFrame, calendar: pd.DataFrame | None, aliases_csv: Path = ALIASES_CSV
                ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Filtre les matchs d'un relevé AVANT toute proposition (objection 18). Un match est écarté si :
    (1) un des deux noms n'est apparié que par un alias NON vérifié ; (2) une équipe y est donnée par
    deux noms différents dans le même relevé (non injectif) ou joue deux fois le même jour ;
    (3) le couple (domicile, extérieur) n'existe pas à cette date dans le calendrier
    (``calendar`` : colonnes league, date, home_team, away_team ; fixtures football-data / af_fixtures).
    Renvoie (lignes gardées, écarts [{match_id, raison, ...}])."""
    if rows.empty:
        return rows, []
    verified = verified_map(read_aliases(aliases_csv))
    bad: dict[str, dict[str, Any]] = {}
    ev = rows.dropna(subset=["match_id"]).drop_duplicates(["snapshot_utc", "match_id", "home_name", "away_name"])
    for r in ev.itertuples(index=False):
        for side in ("home", "away"):
            nm, cn = getattr(r, f"{side}_name"), getattr(r, f"{side}_team")
            if not mapping_is_safe(r.league, nm, cn, verified):
                bad.setdefault(r.match_id, {"match_id": r.match_id, "raison": "alias non vérifié",
                                            "league": r.league, "source_name": nm, "canonical": cn})
    # injectivité par relevé : (relevé, championnat, équipe) -> noms source ; équipe deux fois le même jour
    long = pd.concat([ev.assign(team=ev["home_team"], name=ev["home_name"]),
                      ev.assign(team=ev["away_team"], name=ev["away_name"])], ignore_index=True)
    long["day"] = long["match_id"].str.split("_").str[1]
    for (_snap, _lg, _team), g in long.groupby(["snapshot_utc", "league", "team"]):
        if g["name"].nunique() > 1:
            for mid in g["match_id"]:
                bad.setdefault(mid, {"match_id": mid, "raison": f"deux noms pour {_team} : {sorted(set(g['name']))}"})
    for (_lg, _team, _day), g in long.drop_duplicates(["match_id", "team"]).groupby(["league", "team", "day"]):
        if g["match_id"].nunique() > 1:
            for mid in g["match_id"]:
                bad.setdefault(mid, {"match_id": mid, "raison": f"{_team} joue deux fois le {_day}"})
    for r in ev.itertuples(index=False):
        if r.home_team == r.away_team:
            bad.setdefault(r.match_id, {"match_id": r.match_id, "raison": "même équipe des deux côtés"})
    # calendrier
    if calendar is None:
        for mid in ev["match_id"]:
            bad.setdefault(mid, {"match_id": mid, "raison": "calendrier indisponible"})
    else:
        cal = {(str(a), str(b)[:10], str(c), str(d)) for a, b, c, d in
               calendar[["league", "date", "home_team", "away_team"]].itertuples(index=False, name=None)}
        for r in ev.itertuples(index=False):
            key = (r.league, r.match_id.split("_")[1], r.home_team, r.away_team)
            if key not in cal:
                bad.setdefault(r.match_id, {"match_id": r.match_id, "raison": "absent du calendrier à cette date"})
    keep = rows[~rows["match_id"].isin(bad)]
    return keep, list(bad.values())


def revalidate_snapshots(con: sqlite3.Connection, aliases_csv: Path = ALIASES_CSV,
                         calendar: pd.DataFrame | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
    """Nettoyage des relevés déjà stockés : ré-applique l'appariement SÛR à chaque (nom source -> canonique)
    et met ``home_team``, ``away_team`` et ``match_id`` à NULL quand l'appariement stocké contredit un
    alias figé, s'appuie sur un toponyme partagé seul, n'est pas injectif dans son relevé, ou contredit
    le calendrier quand celui-ci couvre la date. Renvoie les événements corrigés."""
    try:
        ev = pd.read_sql_query("SELECT DISTINCT snapshot_utc, league, event_id, home_name, away_name, home_team, "
                               "away_team, match_id FROM odds_snapshots WHERE match_id IS NOT NULL", con)
    except (sqlite3.OperationalError, pd.errors.DatabaseError):
        return []
    al = read_aliases(aliases_csv)
    frozen = {(a.league, a.source_name): a.canonical for a in al if a.source == PROVIDER}
    other = {(a.league, a.source_name): a.canonical for a in al if a.source == "api_football"}
    fixed: list[dict[str, Any]] = []

    def wrong(lg: str, nm: str, cn: str, cands: dict[str, str]) -> str | None:
        exp = frozen.get((lg, nm)) or other.get((lg, nm))
        if exp is not None:
            return None if exp == cn else f"alias figé {nm!r} -> {exp!r}"
        if nm == cn:
            return None
        got, _m = best_match_safe(nm, cands)
        return None if got == cn else f"appariement non sûr {nm!r} -> {cn!r}"

    cand_cache: dict[str, dict[str, str]] = {}
    for lg in ev["league"].unique():
        cand_cache[lg] = {normalize(c): c for c in set(ev.loc[ev["league"] == lg, "home_team"]) |
                          set(ev.loc[ev["league"] == lg, "away_team"]) | set(canonical_names(con, lg))}
    for r in ev.itertuples(index=False):
        why = wrong(r.league, r.home_name, r.home_team, cand_cache[r.league]) or \
            wrong(r.league, r.away_name, r.away_team, cand_cache[r.league])
        if why:
            fixed.append({"snapshot_utc": r.snapshot_utc, "event_id": r.event_id, "match_id": r.match_id, "raison": why})
    long = pd.concat([ev.assign(team=ev["home_team"], name=ev["home_name"]),
                      ev.assign(team=ev["away_team"], name=ev["away_name"])], ignore_index=True)
    for (snap, _lg, team), g in long.groupby(["snapshot_utc", "league", "team"]):
        if g["name"].nunique() > 1:
            for r in g.itertuples(index=False):
                fixed.append({"snapshot_utc": snap, "event_id": r.event_id, "match_id": r.match_id,
                              "raison": f"non injectif : {sorted(set(g['name']))} -> {team!r}"})
    if calendar is not None and not calendar.empty:
        cal = {(str(a), str(b)[:10], str(c), str(d)) for a, b, c, d in
               calendar[["league", "date", "home_team", "away_team"]].itertuples(index=False, name=None)}
        covered = {(k[0], k[1]) for k in cal}
        for r in ev.itertuples(index=False):
            day = r.match_id.split("_")[1]
            if (r.league, day) in covered and (r.league, day, r.home_team, r.away_team) not in cal:
                fixed.append({"snapshot_utc": r.snapshot_utc, "event_id": r.event_id, "match_id": r.match_id,
                              "raison": "absent du calendrier à cette date"})
    if fixed and not dry_run:
        con.executemany("UPDATE odds_snapshots SET home_team = NULL, away_team = NULL, match_id = NULL "
                        "WHERE snapshot_utc = ? AND event_id = ?",
                        sorted({(f["snapshot_utc"], f["event_id"]) for f in fixed}))
        con.commit()
    return fixed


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
        names, unresolved = resolve_names([n for n in names_in if n], lg, canonical_names(client.con, lg),
                                          aliases_csv=client.aliases_csv)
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
    install_log_redaction()  # après basicConfig : urllib3 bridé à WARNING + filtre sur le handler racine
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
