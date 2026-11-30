"""Compte les propositions en attente de `lineups` (bibliothèque standard uniquement, AUCUN appel d'API).

Usage : python scripts/pending_check.py [data/live/state.sqlite] [--minutes 150]
Affiche `pending=N` (et l'écrit dans $GITHUB_OUTPUT s'il existe). N = propositions actives, non
réglées, pas encore relues, dont le coup d'envoi est dans les `--minutes` prochaines minutes.
Sert à la tâche planifiée horaire : si N = 0, elle s'arrête sans installer ni appeler quoi que ce soit.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from datetime import UTC, datetime, timedelta


def count(path: str, minutes: int = 150, now: datetime | None = None) -> int:
    if not os.path.exists(path):
        return 0
    now = now or datetime.now(UTC)
    lo = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    hi = (now + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    con = sqlite3.connect(path)
    try:
        return int(con.execute(
            "SELECT COUNT(*) FROM picks WHERE status IN ('proposée', 'mise à jour') AND result IS NULL "
            "AND lineup_checked_utc IS NULL AND kickoff_utc > ? AND kickoff_utc <= ?", (lo, hi)).fetchone()[0])
    except sqlite3.OperationalError:
        return 0
    finally:
        con.close()


def main(argv: list[str]) -> int:
    path = next((a for a in argv if not a.startswith("--") and not a.isdigit()), "data/live/state.sqlite")
    minutes = int(argv[argv.index("--minutes") + 1]) if "--minutes" in argv else 150
    n = count(path, minutes)
    print(f"pending={n}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"pending={n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
