"""Garde horaire de la tâche GitHub Actions (bibliothèque standard uniquement, AUCUN appel aux API de cotes).

Usage : python scripts/schedule_guard.py <today|observe|poll-lineups|settle> [data/live/state.sqlite] [--now ISO]
Affiche ``run=true|false`` et ``reason=…`` (et les écrit dans $GITHUB_OUTPUT s'il existe).

Pourquoi : cron GitHub est en UTC, sans heure d'été. Chaque tâche est donc planifiée aux DEUX heures
UTC possibles (hiver UTC+1, été UTC+2) et cette garde ne laisse passer que celle qui tombe à la bonne
heure de Paris (zoneinfo gère le changement d'heure), une seule fois par jour (repère dans ``runs``).

* today        : mardi ou vendredi, à partir de 13:00 heure de Paris (= 12:00 à Londres, l'heure du
                 relevé ``info_cutoff`` du modèle), une seule fois par jour.
* observe      : chaque jour à partir de 12:10 heure de Paris (jusqu'à 16:00), une seule fois par jour ; jamais
                 le mardi ni le vendredi (observe est alors lancé dans la tâche today de 13:05, après les
                 propositions, pour réutiliser son relevé de cotes et citer les propositions).
* poll-lineups : de 11:00 à 23:59 heure de Paris ; ne continue QUE s'il y a une proposition en attente
                 dans les 150 min (scripts/pending_check.py) ou un message Telegram non lu (getUpdates,
                 ``limit=1`` sans consommer le message). Sinon sortie immédiate : ni installation ni API.
* settle       : à partir de 23:25 heure de Paris (jusqu'à 03:00), une fois par 20 h, et seulement s'il
                 reste une proposition ou une observation terminée à régler.

Le jeton Telegram (variable TELEGRAM_BOT_TOKEN) n'est jamais affiché : en cas d'erreur, seul le type
d'erreur est écrit. Un webhook actif (409) produit un avertissement clair ; il n'est jamais supprimé.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pending_check import count as pending_count

PARIS = ZoneInfo("Europe/Paris")
ROOT = Path(__file__).resolve().parents[1]
WEBHOOK = ("ce bot est déjà utilisé par un autre service (webhook) : crée un bot dédié avec @BotFather "
           "ou désactive les réponses (notify.telegram.read_replies: false)")
RUNS_DDL = "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, command TEXT, " \
           "credits INTEGER, message TEXT)"


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ran_since(db: str, commands: tuple[str, ...], since: datetime) -> bool:
    if not os.path.exists(db):
        return False
    con = sqlite3.connect(db)
    try:
        q = f"SELECT COUNT(*) FROM runs WHERE command IN ({', '.join('?' * len(commands))}) AND utc >= ?"
        return con.execute(q, (*commands, iso(since))).fetchone()[0] > 0
    except sqlite3.OperationalError:
        return False
    finally:
        con.close()


def mark(db: str, command: str, now: datetime) -> None:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    try:
        con.execute(RUNS_DDL)
        con.execute("INSERT INTO runs (utc, command, credits, message) VALUES (?, ?, 0, 'garde horaire')",
                    (iso(now), command))
        con.commit()
    finally:
        con.close()


def to_settle(db: str, now: datetime) -> int:
    if not os.path.exists(db):
        return 0
    con = sqlite3.connect(db)
    try:
        n = int(con.execute("SELECT COUNT(*) FROM picks WHERE result IS NULL AND kickoff_utc <= ?",
                            (iso(now - timedelta(hours=2)),)).fetchone()[0])
    except sqlite3.OperationalError:
        n = 0
    try:  # mode Observation : observations terminées sans résultat (en attente jusqu'au lendemain)
        n += int(con.execute("SELECT COUNT(*) FROM observations WHERE result IS NULL AND kickoff_utc <= ?",
                             (iso(now - timedelta(hours=2)),)).fetchone()[0])
    except sqlite3.OperationalError:
        pass
    finally:
        con.close()
    return n


def read_replies_enabled(config_path: Path = ROOT / "config.yaml") -> bool:
    try:
        m = re.search(r"^\s*read_replies:\s*(\w+)", config_path.read_text(encoding="utf-8"), re.MULTILINE)
    except OSError:
        return True
    return not (m and m.group(1).lower() == "false")


def telegram_waiting(db: str, token: str | None, opener=urllib.request.urlopen) -> int:
    """Nombre (0 ou 1) de messages Telegram non traités. N'avance pas l'offset : rien n'est consommé."""
    if not token or not read_replies_enabled():
        return 0
    offset = None
    if os.path.exists(db):
        con = sqlite3.connect(db)
        try:
            r = con.execute("SELECT value FROM telegram_state WHERE key = 'offset'").fetchone()
            offset = int(r[0]) if r else None
        except sqlite3.OperationalError:
            pass
        finally:
            con.close()
    body = {"limit": 1, "timeout": 0, "allowed_updates": ["message"]}
    if offset is not None:
        body["offset"] = offset
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/getUpdates", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    code = 0
    try:
        with opener(req, timeout=15) as r:
            return min(1, len(json.loads(r.read().decode("utf-8")).get("result") or []))
    except urllib.error.HTTPError as exc:  # jamais str(exc) / exc.url : l'URL contient le jeton
        code = exc.code
    except Exception as exc:  # noqa: BLE001
        print(f"Telegram : vérification impossible ({type(exc).__name__}) : on continue par prudence.")
        return 1
    if code == 409:
        print(f"::warning::Telegram : {WEBHOOK}")
        return 0
    print(f"Telegram : vérification impossible (HTTP {code}) : on continue par prudence.")
    return 1


def decide(command: str, db: str, now: datetime, token: str | None = None, opener=urllib.request.urlopen) -> tuple[bool, str]:
    local = now.astimezone(PARIS)
    hm = local.hour * 60 + local.minute
    if command == "today":
        if local.weekday() not in (1, 4):
            return False, f"pas un mardi ni un vendredi ({local:%A})"
        if hm < 13 * 60:
            return False, f"{local:%H:%M} à Paris : avant le relevé de 13:00 (12:00 à Londres)"
        start = local.replace(hour=0, minute=0, second=0, microsecond=0)
        if ran_since(db, ("cron:today", "today:done"), start):
            return False, "today déjà lancé aujourd'hui"
        mark(db, "cron:today", now)
        return True, f"{local:%a %H:%M} à Paris : relevé + propositions"
    if command == "observe":
        if local.weekday() in (1, 4):
            return False, "mardi ou vendredi : observe est lancé avec today à 13:05"
        if not 12 * 60 + 10 <= hm < 16 * 60:
            return False, f"{local:%H:%M} à Paris : hors de la plage 12:10-16:00"
        start = local.replace(hour=0, minute=0, second=0, microsecond=0)
        if ran_since(db, ("cron:observe", "observe:done"), start):
            return False, "observe déjà lancé aujourd'hui"
        mark(db, "cron:observe", now)
        return True, f"{local:%a %H:%M} à Paris : observation du jour (ne pas miser)"
    if command == "poll-lineups":
        if not 11 <= local.hour <= 23:
            return False, f"{local:%H:%M} à Paris : hors de la plage 11:00-23:59"
        n = pending_count(db, 150, now.astimezone(UTC))
        m = telegram_waiting(db, token, opener) if n == 0 else 0
        if n == 0 and m == 0:
            return False, "aucune proposition en attente et aucun message Telegram : sortie immédiate"
        return True, f"{n} proposition(s) en attente, {m} message(s) Telegram"
    if command == "settle":
        if not (hm >= 23 * 60 + 25 or local.hour < 3):
            return False, f"{local:%H:%M} à Paris : avant 23:25"
        if ran_since(db, ("cron:settle",), now - timedelta(hours=20)):
            return False, "settle déjà lancé"
        n = to_settle(db, now)
        if n == 0:
            return False, "rien à régler : sortie immédiate"
        mark(db, "cron:settle", now)
        return True, f"{n} proposition(s) ou observation(s) à régler"
    return True, f"commande {command} : pas de garde"


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    command = argv[0]
    rest = [a for a in argv[1:]]
    now = datetime.now(UTC)
    if "--now" in rest:
        i = rest.index("--now")
        now = datetime.fromisoformat(rest[i + 1].replace("Z", "+00:00"))
        del rest[i:i + 2]
    db = rest[0] if rest else "data/live/state.sqlite"
    ok, why = decide(command, db, now, os.environ.get("TELEGRAM_BOT_TOKEN") or None)
    print(f"run={'true' if ok else 'false'}")
    print(f"reason={why}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"run={'true' if ok else 'false'}\nreason={why}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
