"""Construction de bout en bout de data/footpicks.sqlite (idempotent).

    PYTHONPATH=src python -m footpicks.data.build [--offline] [--no-understat] [--allow-unmatched]

Étapes : téléchargement football-data (cache) → téléchargement Understat (cache) →
correspondance des noms (team_aliases.csv) → appariement xG → écriture SQLite → contrôles qualité.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from footpicks.data import football_data, quality, understat
from footpicks.data.db import write_db
from footpicks.data.http import PoliteClient
from footpicks.data.team_names import (
    ALIASES_CSV,
    attach_xg,
    propose_aliases,
    read_aliases,
    write_aliases,
)

log = logging.getLogger("footpicks.data.build")


class UnmatchedTeamsError(RuntimeError):
    pass


def team_names_table(fd: pd.DataFrame, aliases: list) -> pd.DataFrame:
    fd_names = sorted(set(fd["home_team"]) | set(fd["away_team"]))
    rows = [("football_data", n, n) for n in fd_names]
    rows += [("understat", a.source_name, a.canonical) for a in aliases if a.source == "understat"]
    # Alias des autres sources (api_football, odds_api) figés dans team_aliases.csv.
    rows += [(a.source, a.source_name, a.canonical) for a in read_aliases(ALIASES_CSV)
             if a.source not in ("understat", "football_data")]
    t = pd.DataFrame(rows, columns=["source", "source_name", "canonical"]).drop_duplicates()
    clash = t[t.duplicated(["source", "source_name"], keep=False)]
    if len(clash):
        raise ValueError(f"nom source associé à plusieurs noms canoniques :\n{clash}")
    return t


def build(
    db_path: Path | None = None,
    offline: bool = False,
    use_understat: bool = True,
    allow_unmatched: bool = False,
    aliases_csv: Path = ALIASES_CSV,
) -> pd.DataFrame:
    client = PoliteClient()
    if not offline:
        football_data.download_all(client=client)
        if use_understat:
            understat.fetch_all(client=client)
    fd = football_data.load_all()
    if fd.empty:
        raise RuntimeError("aucun CSV football-data en cache")
    us = understat.load_all() if use_understat else understat.load_all(leagues=[])
    log.info("football-data : %d matchs ; Understat : %d matchs", len(fd), len(us))

    frozen = read_aliases(aliases_csv)
    aliases, unresolved = propose_aliases(us, fd, frozen)
    known = {(a.league, a.source_name) for a in frozen}
    new = [a for a in aliases if (a.league, a.source_name) not in known and a.source_name != a.canonical]
    if new:
        for a in new:
            log.warning("alias proposé automatiquement (à vérifier) : %s %r -> %r [%s]",
                        a.league, a.source_name, a.canonical, a.method)
        write_aliases(frozen + new, aliases_csv)
    if unresolved:
        msg = "noms Understat non appariés : " + ", ".join(f"{lg} {s} {n!r}" for lg, s, n in unresolved)
        if not allow_unmatched:
            raise UnmatchedTeamsError(msg)
        log.error(msg)
    used = [a for a in aliases if a.source_name != a.canonical]
    matches = attach_xg(fd, us, aliases)
    by_key = {(a.source, a.league, a.source_name): a for a in frozen + aliases}
    write_db(matches, team_names_table(fd, list(by_key.values())), db_path)

    res = quality.run_all(matches)
    for line in quality.summarize(res):
        log.info("qualité — %s", line)
    if not us.empty:
        xr = res["xg_match_rate"]
        low = xr[(xr["rate"] < 0.99) & (xr["season"].isin(us["season"].unique()))]
        if len(low):
            log.warning("taux d'appariement xG < 99 %% :\n%s", low.to_string(index=False))
    log.info("%d alias Understat utilisés", len(used))
    return matches


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Construit data/footpicks.sqlite")
    ap.add_argument("--db", type=Path, default=None, help="chemin de la base (défaut : config)")
    ap.add_argument("--offline", action="store_true", help="n'utilise que le cache disque")
    ap.add_argument("--no-understat", action="store_true", help="ignore Understat (xG NULL)")
    ap.add_argument("--allow-unmatched", action="store_true", help="tolère des noms Understat non appariés")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        m = build(args.db, offline=args.offline, use_understat=not args.no_understat,
                  allow_unmatched=args.allow_unmatched)
    except UnmatchedTeamsError as exc:
        log.error("%s", exc)
        return 2
    print(f"OK : {len(m)} matchs, xG appariés : {int(m['home_xg'].notna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
