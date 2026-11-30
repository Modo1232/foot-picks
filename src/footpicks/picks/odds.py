"""Cotes du jour (The Odds API) : relevé horodaté dans la limite du budget, lecture du dernier
relevé, consensus du marché sans marge, entrées « marché » du modèle.

Lecture seule : aucune connexion à un compte de bookmaker, aucun pari. Les cotes Winamax et
Betclic sont lues sur The Odds API, jamais sur les sites des bookmakers.
"""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest.engine import consensus_fair_probs
from footpicks.backtest.metrics import devig_method
from footpicks.data import odds_api
from footpicks.data.odds_api import (
    OddsApiClient,
    OddsApiError,
    canonical_names,
    parse_odds,
    request_cost,
    resolve_names,
    store_snapshots,
)
from footpicks.data.usage import BudgetExceeded
from footpicks.markets import devig
from footpicks.picks.state import live_cfg

log = logging.getLogger("footpicks.picks.odds")

SEL_OUTCOMES = {"H": ("h2h", "H"), "D": ("h2h", "D"), "A": ("h2h", "A"), "O2.5": ("totals", "Over"),
                "U2.5": ("totals", "Under")}
MARKET_SELECTIONS = {"h2h": ["H", "D", "A"], "totals": ["O2.5", "U2.5"]}
ENGINE_MARKET = {"h2h": "1X2", "totals": "OU25"}
BOOK_LABEL = {"winamax_fr": "Winamax", "betclic_fr": "Betclic", "pinnacle": "Pinnacle", "unibet_fr": "Unibet",
              "pmu_fr": "PMU", "netbet_fr": "NetBet"}


def book_label(key: str) -> str:
    return BOOK_LABEL.get(key, key)


@dataclass
class SnapshotReport:
    planned: dict[str, int] = field(default_factory=dict)   # championnat -> coût prévu
    called: dict[str, str] = field(default_factory=dict)    # championnat -> résumé
    reused: dict[str, str] = field(default_factory=dict)    # championnat -> heure du relevé réutilisé
    refused: dict[str, str] = field(default_factory=dict)   # championnat -> raison
    credits: int = 0
    used_after: int | None = None


def last_snapshot_time(con: sqlite3.Connection, league: str, markets: Iterable[str] | None = None) -> str | None:
    q = "SELECT MAX(snapshot_utc) FROM odds_snapshots WHERE league = ?"
    args: list[Any] = [league]
    if markets:
        ms = list(markets)
        q += f" AND market IN ({', '.join('?' * len(ms))})"
        args += ms
    try:
        return con.execute(q, args).fetchone()[0]
    except sqlite3.OperationalError:
        return None


def take_snapshot(client: OddsApiClient, leagues: list[str], config: dict[str, Any], now: pd.Timestamp,
                  markets: list[str] | None = None, max_calls: int | None = None, reuse_hours: float | None = None,
                  allowed_credits: int | None = None) -> SnapshotReport:
    """Relève les cotes des championnats demandés (ordre = priorité). Coût calculé AVANT chaque
    appel ; refus si le budget du mois (ou ``allowed_credits``) serait dépassé. Un relevé de moins
    de ``reuse_hours`` heures est réutilisé (0 crédit)."""
    lc = live_cfg(config)
    markets = markets or list(lc.get("markets", ["h2h", "totals"]))
    books = list(lc.get("bookmakers") or config["odds_api"].get("bookmakers"))
    sports = dict(config["odds_api"].get("sports") or odds_api.DEFAULT_SPORTS)
    cost = request_cost(markets, None, books)
    max_calls = int(max_calls if max_calls is not None else lc.get("max_odds_calls_per_run", 5))
    reuse_hours = float(reuse_hours if reuse_hours is not None else lc.get("snapshot_reuse_hours", 3))
    rep = SnapshotReport()
    n_calls = 0
    for lg in leagues:
        last = last_snapshot_time(client.con, lg, markets)
        if last and reuse_hours > 0 and (now - pd.Timestamp(last)) < pd.Timedelta(hours=reuse_hours):
            rep.reused[lg] = last
            continue
        rep.planned[lg] = cost
        if not client.has_key:
            rep.refused[lg] = "clé ODDS_API_KEY absente"
            continue
        if n_calls >= max_calls:
            rep.refused[lg] = f"plafond de {max_calls} appel(s) par exécution"
            continue
        if allowed_credits is not None and rep.credits + cost > allowed_credits:
            rep.refused[lg] = f"budget : {cost} crédits demandés, {allowed_credits - rep.credits} autorisés (réserve lineups)"
            continue
        before = client.credits_spent
        try:
            events = client.odds(sports[lg], markets=markets, bookmakers=books)
        except BudgetExceeded as exc:
            rep.refused[lg] = str(exc)
            continue
        except OddsApiError as exc:
            rep.refused[lg] = f"erreur : {exc}"
            rep.credits += client.credits_spent - before
            n_calls += 1
            continue
        n_calls += 1
        rep.credits += client.credits_spent - before
        snap = client.clock().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        names_in = {ev.get("home_team") for ev in events} | {ev.get("away_team") for ev in events}
        names, unresolved = resolve_names([n for n in names_in if n], lg, canonical_names(client.con, lg),
                                          aliases_csv=client.aliases_csv)
        n = store_snapshots(client.con, parse_odds(events, lg, snap, names))
        rep.called[lg] = f"{len(events)} matchs, {n} cotes" + (f", noms non appariés : {unresolved}" if unresolved else "")
    rep.used_after = client.used_this_month()
    return rep


def latest_odds(con: sqlite3.Connection, match_ids: Iterable[str] | None = None, before_utc: str | None = None,
                leagues: Iterable[str] | None = None) -> pd.DataFrame:
    """Cotes du DERNIER relevé (par match et bookmaker/marché) antérieur à ``before_utc``."""
    q = "SELECT * FROM odds_snapshots WHERE match_id IS NOT NULL"
    args: list[Any] = []
    if match_ids is not None:
        ids = list(match_ids)
        if not ids:
            return pd.DataFrame()
        q += f" AND match_id IN ({', '.join('?' * len(ids))})"
        args += ids
    if leagues is not None:
        ls = list(leagues)
        q += f" AND league IN ({', '.join('?' * len(ls))})"
        args += ls
    if before_utc:
        q += " AND snapshot_utc < ?"
        args.append(before_utc)
    try:
        df = pd.read_sql_query(q, con, params=args)
    except (sqlite3.OperationalError, pd.errors.DatabaseError):
        return pd.DataFrame()
    if df.empty:
        return df
    df = df[(df["market"] == "h2h") | ((df["market"] == "totals") & (df["point"] == 2.5))]
    last = df.groupby(["match_id", "bookmaker", "market"])["snapshot_utc"].transform("max")
    return df[df["snapshot_utc"] == last].reset_index(drop=True)


def book_odds(rows: pd.DataFrame) -> dict[str, dict[str, dict[str, list[float]]]]:
    """{match_id: {market: {bookmaker: [cotes dans l'ordre H,D,A ou Over,Under]}}} (marchés complets)."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    order = {"h2h": ["H", "D", "A"], "totals": ["Over", "Under"]}
    for (mid, mk, bk), g in rows.groupby(["match_id", "market", "bookmaker"]):
        s = g.set_index("selection")["odds"]
        if all(o in s.index for o in order[mk]):
            out.setdefault(mid, {}).setdefault(mk, {})[bk] = [float(s[o]) for o in order[mk]]
    return out


def snapshot_time(rows: pd.DataFrame, match_id: str, bookmaker: str, market: str) -> str | None:
    r = rows[(rows["match_id"] == match_id) & (rows["bookmaker"] == bookmaker) & (rows["market"] == market)]
    return None if r.empty else str(r["snapshot_utc"].max())


def fair_probs(books: dict[str, list[float]], exclude: str | None = None, config: dict[str, Any] | None = None,
               method: str | None = None) -> np.ndarray:
    """Consensus sans marge, bookmaker proposé exclu, MÊME dévigoration que le backtest
    (``metrics.devig_method`` : « power » par défaut, objection 15)."""
    return consensus_fair_probs(books, exclude=exclude, method=method or devig_method(config))


def reference_close(books: dict[str, list[float]], exclude: str | None = None, config: dict[str, Any] | None = None,
                    method: str | None = None) -> tuple[np.ndarray, str]:
    """Référence de clôture pour la CLV : Pinnacle sans marge s'il est relevé, sinon le consensus
    (bookmaker proposé exclu) ; dévigoration ``metrics.devig_method`` comme le backtest."""
    method = method or devig_method(config)
    pin = books.get("pinnacle")
    if pin is not None and np.all(np.isfinite(pin)):
        return devig(np.asarray(pin, dtype=float), method=method), "pinnacle"
    return consensus_fair_probs(books, exclude=exclude, method=method), "consensus"


def model_market_inputs(odds: dict[str, dict[str, dict[str, list[float]]]], match_id: str) -> dict[str, float]:
    """Cotes « d'ouverture » au format football-data pour l'entrée marché du modèle :
    Pinnacle (ps_*, p_o25/p_u25) s'il est relevé, et moyenne des cotes de tous les bookmakers
    relevés (avg_*, comme la colonne Avg de football-data). NaN sinon."""
    out = {c: np.nan for c in ["ps_h", "ps_d", "ps_a", "p_o25", "p_u25", "avg_h", "avg_d", "avg_a", "avg_o25", "avg_u25"]}
    m = odds.get(match_id, {})
    h2h, tot = m.get("h2h", {}), m.get("totals", {})
    if "pinnacle" in h2h:
        out["ps_h"], out["ps_d"], out["ps_a"] = h2h["pinnacle"]
    if "pinnacle" in tot:
        out["p_o25"], out["p_u25"] = tot["pinnacle"]
    if h2h:
        out["avg_h"], out["avg_d"], out["avg_a"] = np.mean(list(h2h.values()), axis=0)
    if tot:
        out["avg_o25"], out["avg_u25"] = np.mean(list(tot.values()), axis=0)
    return out


def events_between(rows: pd.DataFrame, days: Iterable[str]) -> pd.DataFrame:
    """Matchs (un par match_id) du relevé dont la date à Londres est dans ``days``."""
    if rows.empty:
        return pd.DataFrame(columns=["match_id", "league", "home_team", "away_team", "commence_utc", "event_id"])
    ev = rows.dropna(subset=["match_id"]).drop_duplicates("match_id")
    ev = ev[ev["match_id"].str.split("_").str[1].isin(set(days))]
    return ev[["match_id", "league", "home_team", "away_team", "commence_utc", "event_id"]].reset_index(drop=True)


def events_on(rows: pd.DataFrame, day: str) -> pd.DataFrame:
    """Matchs (un par match_id) du relevé dont la date à Londres est ``day``."""
    if rows.empty:
        return pd.DataFrame(columns=["match_id", "league", "home_team", "away_team", "commence_utc", "event_id"])
    ev = rows.dropna(subset=["match_id"]).drop_duplicates("match_id")
    ev = ev[ev["match_id"].str.split("_").str[1] == day]
    return ev[["match_id", "league", "home_team", "away_team", "commence_utc", "event_id"]].reset_index(drop=True)
