"""Compteur persistant des appels d'API payants/limités (table SQLite `api_usage`).

Une ligne par (fournisseur, jour UTC). Les en-têtes renvoyés par les API (requêtes restantes /
utilisées) sont mémorisés : ils font foi quand ils sont plus pessimistes que le compteur local.

UN SEUL compteur par API (objection 21) : la base ``counter_path()`` (= ``picks.live.state_db``,
data/live/state.sqlite), que l'appel vienne de la CLI données ou du mode live. Vérification du
quota et enregistrement du coût PRÉVU se font dans la même transaction ``BEGIN IMMEDIATE``
(``reserve``) AVANT l'appel : deux processus ne peuvent pas passer ensemble, et une exception
réseau laisse le coût prévu compté (prudent). ``adjust`` corrige ensuite avec le coût réel lu
dans les en-têtes.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from footpicks.config import ROOT, load_config, path_of

LOCK_TIMEOUT_S = 60.0

USAGE_DDL = """CREATE TABLE IF NOT EXISTS api_usage (
  provider TEXT NOT NULL,
  day TEXT NOT NULL,              -- jour UTC YYYY-MM-DD
  n_requests INTEGER NOT NULL DEFAULT 0,
  credits INTEGER NOT NULL DEFAULT 0,
  header_limit INTEGER,
  header_remaining INTEGER,
  header_used INTEGER,
  updated_at TEXT,
  PRIMARY KEY(provider, day)
)"""


class BudgetExceeded(RuntimeError):
    """L'appel ferait dépasser le budget configuré : il n'est pas envoyé."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def utc_day(now: datetime | None = None) -> str:
    return (now or utc_now()).strftime("%Y-%m-%d")


def counter_path(config: dict | None = None) -> Path:
    """Base du compteur unique : ``picks.live.state_db`` (défaut data/live/state.sqlite)."""
    c = config or load_config()
    p = Path(((c.get("picks") or {}).get("live") or {}).get("state_db", "data/live/state.sqlite"))
    return p if p.is_absolute() else ROOT / p


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(db_path or path_of("db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=LOCK_TIMEOUT_S)
    con.execute(USAGE_DDL)
    con.commit()
    return con


@contextmanager
def immediate(con: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Transaction ``BEGIN IMMEDIATE`` : verrou d'écriture pris AVANT de lire le compteur."""
    if con.in_transaction:
        con.commit()
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
    except BaseException:
        con.rollback()
        raise
    con.commit()


def reserve(con: sqlite3.Connection, provider: str, cost: int, check: Callable[[sqlite3.Connection], None],
            now: datetime | None = None) -> None:
    """Vérifie le quota (``check`` lève BudgetExceeded) ET enregistre le coût prévu (1 requête,
    ``cost`` crédits), atomiquement sous verrou. À appeler AVANT l'appel réseau."""
    with immediate(con):
        check(con)
        _record(con, provider, credits=cost, now=now, count=True)


def adjust(con: sqlite3.Connection, provider: str, planned: int, actual: int | None,
           header_limit: int | None = None, header_remaining: int | None = None, header_used: int | None = None,
           now: datetime | None = None) -> None:
    """Après la réponse : coût réel (``actual``, en-tête) à la place du coût prévu, en-têtes mémorisés."""
    delta = 0 if actual is None else int(actual) - int(planned)
    with immediate(con):
        _record(con, provider, credits=delta, now=now, count=False, header_limit=header_limit,
                header_remaining=header_remaining, header_used=header_used)


def absorb_legacy(con: sqlite3.Connection, schema: str = "fd") -> int:
    """Ancien second compteur (base principale, attachée sous ``schema``) -> compteur unique.

    Les lignes de l'ancienne base y avaient déjà été recopiées par ``max`` (``seed_usage``, supprimé) :
    on garde donc le max par (fournisseur, jour) — jamais la somme, qui compterait deux fois — puis
    on VIDE l'ancienne table pour qu'elle ne soit plus jamais lue ni recopiée. Renvoie le nombre de
    lignes absorbées."""
    try:
        with immediate(con):
            n = con.execute(f"SELECT COUNT(*) FROM {schema}.api_usage").fetchone()[0]
            if not n:
                return 0
            con.execute(
                f"INSERT INTO main.api_usage SELECT * FROM {schema}.api_usage WHERE true "
                "ON CONFLICT(provider, day) DO UPDATE SET n_requests = max(n_requests, excluded.n_requests), "
                "credits = max(credits, excluded.credits), "
                "header_used = max(COALESCE(header_used, 0), COALESCE(excluded.header_used, 0)), "
                "header_remaining = COALESCE(min(header_remaining, excluded.header_remaining), header_remaining, "
                "excluded.header_remaining)")
            con.execute(f"DELETE FROM {schema}.api_usage")
            return int(n)
    except sqlite3.OperationalError:
        return 0


def record(
    con: sqlite3.Connection,
    provider: str,
    credits: int = 1,
    header_limit: int | None = None,
    header_remaining: int | None = None,
    header_used: int | None = None,
    now: datetime | None = None,
    count: bool = True,
) -> None:
    """Enregistre un appel. `count=False` : appel gratuit (ex. /status), seuls les en-têtes sont mémorisés."""
    _record(con, provider, credits, header_limit, header_remaining, header_used, now, count)
    con.commit()


def _record(
    con: sqlite3.Connection,
    provider: str,
    credits: int = 1,
    header_limit: int | None = None,
    header_remaining: int | None = None,
    header_used: int | None = None,
    now: datetime | None = None,
    count: bool = True,
) -> None:
    now = now or utc_now()
    day = utc_day(now)
    con.execute(
        "INSERT INTO api_usage (provider, day, n_requests, credits, updated_at) VALUES (?, ?, 0, 0, ?) "
        "ON CONFLICT(provider, day) DO NOTHING",
        (provider, day, now.isoformat(timespec="seconds")),
    )
    con.execute(
        "UPDATE api_usage SET n_requests = n_requests + ?, credits = credits + ?, updated_at = ?, "
        "header_limit = COALESCE(?, header_limit), header_remaining = COALESCE(?, header_remaining), "
        "header_used = COALESCE(?, header_used) WHERE provider = ? AND day = ?",
        (int(count), int(credits), now.isoformat(timespec="seconds"), header_limit, header_remaining, header_used,
         provider, day),
    )


def day_row(con: sqlite3.Connection, provider: str, day: str) -> dict:
    cur = con.execute(
        "SELECT n_requests, credits, header_limit, header_remaining, header_used FROM api_usage "
        "WHERE provider = ? AND day = ?", (provider, day))
    r = cur.fetchone()
    keys = ["n_requests", "credits", "header_limit", "header_remaining", "header_used"]
    return dict(zip(keys, r, strict=True)) if r else dict.fromkeys(keys, None) | {"n_requests": 0, "credits": 0}


def used_today(con: sqlite3.Connection, provider: str, now: datetime | None = None) -> int:
    """Requêtes consommées aujourd'hui (UTC) : max(compteur local, limite - restant d'après l'en-tête)."""
    r = day_row(con, provider, utc_day(now))
    used = int(r["n_requests"] or 0)
    if r["header_limit"] is not None and r["header_remaining"] is not None:
        used = max(used, int(r["header_limit"]) - int(r["header_remaining"]))
    return used


def used_this_month(con: sqlite3.Connection, provider: str, now: datetime | None = None) -> int:
    """Crédits consommés ce mois civil (UTC) : max(somme locale, dernier `x-requests-used` du mois)."""
    month = utc_day(now)[:7]
    cur = con.execute(
        "SELECT COALESCE(SUM(credits), 0) FROM api_usage WHERE provider = ? AND substr(day, 1, 7) = ?",
        (provider, month))
    local = int(cur.fetchone()[0])
    cur = con.execute(
        "SELECT header_used FROM api_usage WHERE provider = ? AND substr(day, 1, 7) = ? "
        "AND header_used IS NOT NULL ORDER BY day DESC LIMIT 1", (provider, month))
    r = cur.fetchone()
    return max(local, int(r[0])) if r else local
