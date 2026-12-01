"""Compteur persistant des appels d'API payants/limités (table SQLite `api_usage`).

Une ligne par (fournisseur, jour UTC). Les en-têtes renvoyés par les API (requêtes restantes /
utilisées) sont mémorisés : ils font foi quand ils sont plus pessimistes que le compteur local.

UN SEUL compteur par API (objection 21) : la base ``counter_path()`` (= ``picks.live.state_db``,
data/live/state.sqlite), que l'appel vienne de la CLI données ou du mode live. Vérification du
quota et enregistrement du coût PRÉVU se font dans la même transaction ``BEGIN IMMEDIATE``
(``reserve``) AVANT l'appel : deux processus ne peuvent pas passer ensemble, et une exception
réseau laisse le coût prévu compté (prudent). ``adjust`` corrige ensuite avec le coût réel lu
dans les en-têtes.

Fenêtre glissante (Sportmonks : quota PAR HEURE, fenêtre ouverte par la 1re requête) : ``reserve(...,
log_call=True)`` journalise aussi l'heure de chaque appel dans ``api_calls`` (même transaction), lue par
``used_in_window``. Le dernier ``rate_limit`` renvoyé par l'API (restant, remise à zéro) est gardé dans
``api_rate_limit`` et fait foi s'il est plus pessimiste.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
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


CALLS_DDL = [
    "CREATE TABLE IF NOT EXISTS api_calls (provider TEXT NOT NULL, utc TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_api_calls ON api_calls(provider, utc)",
    """CREATE TABLE IF NOT EXISTS api_rate_limit (
  provider TEXT NOT NULL, entity TEXT NOT NULL, remaining INTEGER, resets_utc TEXT, updated_at TEXT,
  PRIMARY KEY(provider, entity))""",
]
CALLS_KEEP_DAYS = 3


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
    for ddl in CALLS_DDL:
        con.execute(ddl)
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
            now: datetime | None = None, log_call: bool = False) -> None:
    """Vérifie le quota (``check`` lève BudgetExceeded) ET enregistre le coût prévu (1 requête,
    ``cost`` crédits), atomiquement sous verrou. À appeler AVANT l'appel réseau.
    ``log_call`` : horodate aussi l'appel dans ``api_calls`` (quota par fenêtre glissante)."""
    now = now or utc_now()
    with immediate(con):
        check(con)
        _record(con, provider, credits=cost, now=now, count=True)
        if log_call:
            con.execute("INSERT INTO api_calls (provider, utc) VALUES (?, ?)", (provider, _iso(now)))
            con.execute("DELETE FROM api_calls WHERE provider = ? AND utc < ?",
                        (provider, _iso(now - timedelta(days=CALLS_KEEP_DAYS))))


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def used_in_window(con: sqlite3.Connection, provider: str, seconds: float, now: datetime | None = None) -> int:
    """Appels journalisés (``reserve(log_call=True)``) dans les ``seconds`` dernières secondes."""
    now = now or utc_now()
    r = con.execute("SELECT COUNT(*) FROM api_calls WHERE provider = ? AND utc > ?",
                    (provider, _iso(now - timedelta(seconds=seconds)))).fetchone()
    return int(r[0])


def set_rate_limit(con: sqlite3.Connection, provider: str, entity: str | None, remaining: int | None,
                   resets_in_seconds: float | None, now: datetime | None = None) -> None:
    """Mémorise le ``rate_limit`` renvoyé par l'API (restant pour l'entité, remise à zéro)."""
    if remaining is None:
        return
    now = now or utc_now()
    resets = _iso(now + timedelta(seconds=float(resets_in_seconds or 3600)))
    with immediate(con):
        con.execute(
            "INSERT INTO api_rate_limit VALUES (?, ?, ?, ?, ?) ON CONFLICT(provider, entity) DO UPDATE SET "
            "remaining=excluded.remaining, resets_utc=excluded.resets_utc, updated_at=excluded.updated_at",
            (provider, entity or "?", int(remaining), resets, _iso(now)))


def rate_limit_remaining(con: sqlite3.Connection, provider: str, now: datetime | None = None) -> int | None:
    """Plus petit ``remaining`` encore valide (remise à zéro pas encore passée), toutes entités ; None sinon."""
    r = con.execute("SELECT MIN(remaining) FROM api_rate_limit WHERE provider = ? AND resets_utc > ?",
                    (provider, _iso(now or utc_now()))).fetchone()
    return None if r is None or r[0] is None else int(r[0])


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
