"""Base SQLite `data/footpicks.sqlite` : écriture des tables et `load_matches`."""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from footpicks.config import path_of
from footpicks.data.football_data import (
    BASE_COLUMNS,
    EXTRA_COLUMNS,
    INT_COLUMNS,
    ODDS_CANONICAL,
)

log = logging.getLogger("footpicks.data.db")

TEXT_COLUMNS = ["match_id", "league", "season", "date", "kickoff", "home_team", "away_team", "ftr"]
XG_COLUMNS = ["home_xg", "away_xg", "understat_id"]
MATCH_COLUMNS: list[str] = (
    ["match_id", "league", "season", "date", "kickoff", "home_team", "away_team"]
    + list(BASE_COLUMNS) + ODDS_CANONICAL + XG_COLUMNS + list(EXTRA_COLUMNS)
)


def _sql_type(col: str) -> str:
    if col in INT_COLUMNS:
        return "INTEGER"
    if col in TEXT_COLUMNS or col == "understat_id":
        return "TEXT"
    return "REAL"


def matches_ddl() -> str:
    cols = ",\n  ".join(
        f"{c} {_sql_type(c)}" + (" PRIMARY KEY" if c == "match_id" else "") + (" NOT NULL" if c in
        ("league", "season", "date", "kickoff", "home_team", "away_team") else "")
        for c in MATCH_COLUMNS
    )
    return f"CREATE TABLE matches (\n  {cols}\n)"


TEAM_NAMES_DDL = (
    "CREATE TABLE team_names (source TEXT NOT NULL, source_name TEXT NOT NULL, "
    "canonical TEXT NOT NULL, PRIMARY KEY(source, source_name))"
)


def default_db_path() -> Path:
    return path_of("db")


REBUILT_TABLES = {"matches", "team_names"}


def _copy_other_tables(con: sqlite3.Connection, old_path: Path) -> None:
    """Recopie dans la nouvelle base les tables alimentées hors build (api_usage, af_*, odds_snapshots…)."""
    con.commit()  # ATTACH est interdit dans une transaction ouverte
    con.execute("ATTACH DATABASE ? AS old", (str(old_path),))
    try:
        objs = con.execute(
            "SELECT type, name, sql FROM old.sqlite_master WHERE sql IS NOT NULL AND type IN ('table', 'index') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY type DESC").fetchall()
        for typ, name, sql in objs:
            tbl = name if typ == "table" else con.execute(
                "SELECT tbl_name FROM old.sqlite_master WHERE name = ?", (name,)).fetchone()[0]
            if tbl in REBUILT_TABLES:
                continue
            con.execute(sql)
            if typ == "table":
                con.execute(f'INSERT INTO main."{name}" SELECT * FROM old."{name}"')
                log.info("table %s conservée", name)
        con.commit()
    finally:
        con.execute("DETACH DATABASE old")


def write_db(matches: pd.DataFrame, team_names: pd.DataFrame, db_path: Path | None = None) -> Path:
    """(Re)crée les tables `matches` et `team_names` (idempotent : fichier temporaire puis remplacement)."""
    db_path = Path(db_path or default_db_path())
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".sqlite.tmp")
    tmp.unlink(missing_ok=True)
    df = matches.reindex(columns=MATCH_COLUMNS)
    if df["match_id"].duplicated().any():
        dups = df.loc[df["match_id"].duplicated(), "match_id"].tolist()[:5]
        raise ValueError(f"match_id en double : {dups}")
    records = [
        tuple(None if pd.isna(v) else (int(v) if c in INT_COLUMNS else v) for c, v in zip(MATCH_COLUMNS, row,
                                                                                           strict=True))
        for row in df.itertuples(index=False, name=None)
    ]
    with sqlite3.connect(tmp) as con:
        con.execute(matches_ddl())
        con.execute("CREATE INDEX idx_matches_league_season ON matches(league, season)")
        con.execute("CREATE INDEX idx_matches_kickoff ON matches(kickoff)")
        con.executemany(
            f"INSERT INTO matches ({', '.join(MATCH_COLUMNS)}) VALUES ({', '.join('?' * len(MATCH_COLUMNS))})",
            records,
        )
        con.execute(TEAM_NAMES_DDL)
        con.executemany(
            "INSERT INTO team_names (source, source_name, canonical) VALUES (?, ?, ?)",
            team_names[["source", "source_name", "canonical"]].drop_duplicates().itertuples(index=False, name=None),
        )
        if db_path.exists():
            _copy_other_tables(con, db_path)
    con.close()
    tmp.replace(db_path)
    log.info("base écrite : %s (%d matchs, %d noms)", db_path, len(df), len(team_names))
    return db_path


def _in_clause(col: str, values: Iterable[str] | None) -> tuple[str, list[str]]:
    if values is None:
        return "", []
    vals = [str(v) for v in values]
    if not vals:
        return " AND 0", []
    return f" AND {col} IN ({', '.join('?' * len(vals))})", vals


def load_matches(
    db_path: str | Path | None = None,
    leagues: Iterable[str] | None = None,
    seasons: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Charge les matchs, triés par `kickoff` (datetime64), colonnes du contrat."""
    db_path = Path(db_path) if db_path else default_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} absente : lancer `python -m footpicks.data.build`")
    where_l, p_l = _in_clause("league", leagues)
    where_s, p_s = _in_clause("season", seasons)
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql_query(f"SELECT * FROM matches WHERE 1=1{where_l}{where_s}", con, params=p_l + p_s)
    con.close()
    df["kickoff"] = pd.to_datetime(df["kickoff"], format="%Y-%m-%dT%H:%M:%S")
    for c in INT_COLUMNS:
        s = pd.to_numeric(df[c], errors="coerce")
        df[c] = s.astype("int64") if s.notna().all() else s.astype("Int64")
    for c in ODDS_CANONICAL + ["home_xg", "away_xg"] + list(EXTRA_COLUMNS):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["understat_id"] = df["understat_id"].astype(object)
    return df.sort_values(["kickoff", "league", "match_id"], kind="stable").reset_index(drop=True)
