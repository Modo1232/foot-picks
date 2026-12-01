"""Base d'état du mode live (``picks.live.state_db``, défaut data/live/state.sqlite, gitignorée).

Tables : ``picks`` (propositions, clé unique match|sélection), ``decisions`` (une décision par
proposition, clé primaire = pas de doublon), ``runs`` (journal des commandes), ``telegram_state``
(offset getUpdates) et ``telegram_updates`` (messages Telegram déjà traités, sans leur contenu). Les tables
``odds_snapshots`` et ``api_usage`` vivent aussi ici (base persistée par la tâche planifiée) ;
``api_usage`` est le compteur UNIQUE de chaque API (objection 21), y compris pour la CLI données ;
la base principale (matches, noms) est attachée sous le nom ``fd``.

Bankrolls : « suivie » = paris réellement placés (confirm) et réglés ; « fictive » = toutes les
propositions non annulées, à la cote proposée. L'outil ne place jamais de pari.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from footpicks.config import ROOT, load_config, path_of
from footpicks.data import usage

log = logging.getLogger("footpicks.picks.state")

DDL = [
    """CREATE TABLE IF NOT EXISTS picks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pick_key TEXT NOT NULL UNIQUE,          -- match_id|sélection : jamais deux fois la même proposition
  created_utc TEXT NOT NULL, updated_utc TEXT,
  decision_date TEXT NOT NULL,            -- jour visé (date du match, Londres)
  league TEXT, match_id TEXT NOT NULL, home_team TEXT, away_team TEXT, kickoff_utc TEXT,
  market TEXT, selection TEXT NOT NULL, kind TEXT DEFAULT 'simple',
  bookmaker TEXT, odds_proposed REAL, odds_current REAL, snapshot_utc TEXT, min_odds REAL,
  p_model REAL, p_market REAL, edge REAL, edge_market REAL, stake REAL,
  model_version TEXT, factors TEXT,
  lineup TEXT, stage TEXT DEFAULT 'avant compo', lineup_checked_utc TEXT,
  status TEXT NOT NULL DEFAULT 'proposée',  -- proposée | mise à jour | annulée
  cancel_reason TEXT,
  result TEXT, settled_utc TEXT, profit_fictive REAL,
  clv REAL, clv_ref TEXT, fair_close REAL)""",
    "CREATE INDEX IF NOT EXISTS idx_picks_date ON picks(decision_date)",
    """CREATE TABLE IF NOT EXISTS decisions (
  pick_id INTEGER PRIMARY KEY REFERENCES picks(id),  -- une seule décision par proposition
  decided_utc TEXT NOT NULL, placed INTEGER NOT NULL,
  real_odds REAL, real_bookmaker TEXT, real_stake REAL, real_edge REAL,
  status TEXT NOT NULL, note TEXT,
  result TEXT, profit_real REAL, settled_utc TEXT)""",
    """CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, command TEXT, credits INTEGER, message TEXT)""",
    # Telegram : offset persistant de getUpdates (clé « offset ») et messages déjà traités (clé unique :
    # un message relu après une coupure n'est jamais traité deux fois). Aucun contenu de message stocké.
    "CREATE TABLE IF NOT EXISTS telegram_state (key TEXT PRIMARY KEY, value TEXT)",
    """CREATE TABLE IF NOT EXISTS telegram_updates (
  update_id INTEGER PRIMARY KEY, utc TEXT NOT NULL, command TEXT, pick_id INTEGER, outcome TEXT)""",
    # Mode Observation (picks/observe.py) : ce que le modèle prédit sur les matchs du jour, SANS mise.
    # Clé unique (jour, match) : une seule observation par match et par jour, jamais réécrite.
    """CREATE TABLE IF NOT EXISTS observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  obs_date TEXT NOT NULL, match_id TEXT NOT NULL, created_utc TEXT NOT NULL,
  league TEXT, home_team TEXT, away_team TEXT, kickoff_utc TEXT, model_version TEXT,
  p_h REAL, p_d REAL, p_a REAL, favorite TEXT,                 -- modèle (H/D/A)
  m_h REAL, m_d REAL, m_a REAL, market_favorite TEXT,          -- marché sans marge (devig power)
  market_source TEXT, market_books TEXT, odds_json TEXT, snapshot_utc TEXT,
  fthg INTEGER, ftag INTEGER, result TEXT, result_source TEXT, settled_utc TEXT,
  model_ok INTEGER, market_ok INTEGER, ll_model REAL, ll_market REAL,
  UNIQUE(obs_date, match_id))""",
    "CREATE INDEX IF NOT EXISTS idx_obs_date ON observations(obs_date)",
]

ACTIVE = ("proposée", "mise à jour")


def live_cfg(config: dict | None = None) -> dict[str, Any]:
    c = config or load_config()
    return (c.get("picks") or {}).get("live") or {}


def state_path(config: dict | None = None) -> Path:
    p = Path(live_cfg(config).get("state_db", "data/live/state.sqlite"))
    return p if p.is_absolute() else ROOT / p


def utc_iso(dt: datetime | pd.Timestamp | None = None) -> str:
    ts = pd.Timestamp(dt if dt is not None else datetime.now(UTC))
    ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path | str | None = None, main_db: Path | str | None = None) -> sqlite3.Connection:
    """Ouvre (et crée) la base d'état ; attache la base principale sous ``fd`` si elle existe."""
    p = Path(path) if path else state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = usage.connect(p)  # crée api_usage
    for ddl in DDL:
        con.execute(ddl)
    con.commit()
    mdb = Path(main_db) if main_db else path_of("db")
    if mdb.exists() and mdb.resolve() != p.resolve():
        con.execute("ATTACH DATABASE ? AS fd", (str(mdb),))
        n = usage.absorb_legacy(con, "fd")  # ancien second compteur -> compteur unique, une fois
        if n:
            log.info("compteur d'API : %d ligne(s) de l'ancienne base absorbée(s)", n)
    return con


def log_run(con: sqlite3.Connection, command: str, credits: int = 0, message: str = "") -> None:
    con.execute("INSERT INTO runs (utc, command, credits, message) VALUES (?, ?, ?, ?)",
                (utc_iso(), command, int(credits), message[:500]))
    con.commit()


# --------------------------------------------------------------------------- lecture
def picks_df(con: sqlite3.Connection, where: str = "1=1", params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM picks WHERE {where} ORDER BY kickoff_utc, id", con, params=params)


def decisions_df(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("SELECT d.*, p.match_id, p.selection, p.decision_date, p.p_model, p.kickoff_utc "
                             "FROM decisions d JOIN picks p ON p.id = d.pick_id ORDER BY d.pick_id", con)


def bankrolls(con: sqlite3.Connection, config: dict | None = None) -> dict[str, float]:
    initial = float((config or load_config())["bankroll"]["initial"])
    real = con.execute("SELECT COALESCE(SUM(profit_real), 0) FROM decisions WHERE placed = 1 "
                       "AND profit_real IS NOT NULL").fetchone()[0]
    fict = con.execute("SELECT COALESCE(SUM(profit_fictive), 0) FROM picks WHERE status != 'annulée' "
                       "AND profit_fictive IS NOT NULL").fetchone()[0]
    return {"initial": initial, "real": initial + float(real), "fictive": initial + float(fict)}


# --------------------------------------------------------------------------- écriture
def insert_pick(con: sqlite3.Connection, row: dict[str, Any]) -> int | None:
    """Insère une proposition ; None si la clé existe déjà (pas de doublon)."""
    row = dict(row)
    if isinstance(row.get("factors"), (list, dict)):
        row["factors"] = json.dumps(row["factors"], ensure_ascii=False)
    row.setdefault("created_utc", utc_iso())
    row.setdefault("pick_key", f"{row['match_id']}|{row['selection']}")
    cols = list(row)
    try:
        cur = con.execute(f"INSERT INTO picks ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                          [row[c] for c in cols])
    except sqlite3.IntegrityError:
        log.info("proposition déjà enregistrée : %s", row["pick_key"])
        return None
    con.commit()
    return int(cur.lastrowid)


def update_pick(con: sqlite3.Connection, pick_id: int, **fields: Any) -> None:
    fields["updated_utc"] = utc_iso()
    sets = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE picks SET {sets} WHERE id = ?", [*fields.values(), int(pick_id)])
    con.commit()


class DuplicateDecision(RuntimeError):
    pass


def insert_decision(con: sqlite3.Connection, pick_id: int, **fields: Any) -> None:
    """Une seule décision par proposition (clé primaire) : DuplicateDecision sinon."""
    fields = {"pick_id": int(pick_id), "decided_utc": utc_iso(), **fields}
    cols = list(fields)
    try:
        con.execute(f"INSERT INTO decisions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    list(fields.values()))
    except sqlite3.IntegrityError as exc:
        raise DuplicateDecision(f"décision déjà enregistrée pour la proposition #{pick_id} (pas de doublon)") from exc
    con.commit()
