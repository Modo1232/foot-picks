"""Groupe ``lineup_`` : composition officielle connue ou non. RELEVÉ TARDIF UNIQUEMENT. NON TESTABLE.

Une compo officielle est publiée ~1 h avant le coup d'envoi : elle n'existe jamais au relevé du
vendredi (``info_cutoff``). Historique : 0 % des matchs (offre Free d'API-Football, 1 requête par
compo, compte suspendu) ; seules 4 compos de la saison en cours sont en base (``af_lineups``).
Ce groupe est donc une INTERFACE : il est calculé (pour le futur relevé tardif) mais n'a jamais pu
être évalué ; il n'entre dans aucun modèle.

* ``lineup_known`` : 1 si les deux compos officielles sont en base, sinon 0 (feature neutre :
  constante 0 sur tout l'historique) ;
* ``lineup_{side}_changes`` : titulaires absents de la compo officielle précédente de l'équipe
  (NaN si l'une des deux compos manque).
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.features.lineup")

AVAILABLE_AT = "kickoff_minus_1h"
COLUMNS = ["lineup_known", "lineup_home_changes", "lineup_away_changes"]


def load_lineups(db_path: str | Path | None = None) -> pd.DataFrame:
    """Titulaires des compos en base : match_id, team_id, player_id, kickoff_utc, side (home/away)."""
    from footpicks.config import path_of

    cols = ["match_id", "team_id", "player_id", "kickoff_utc", "side"]
    p = Path(db_path) if db_path else path_of("db")
    if not p.exists():
        return pd.DataFrame(columns=cols)
    with sqlite3.connect(p) as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"af_lineups", "af_fixtures"} <= names:
            return pd.DataFrame(columns=cols)
        lu = pd.read_sql_query(
            "SELECT l.match_id, l.team_id, l.player_id, f.kickoff_utc, "
            "CASE WHEN l.team_id = f.home_id THEN 'home' ELSE 'away' END AS side "
            "FROM af_lineups l JOIN af_fixtures f ON f.fixture_id = l.fixture_id "
            "WHERE l.starter = 1 AND l.match_id IS NOT NULL", con)
    con.close()
    return lu[cols]


def compute(df: pd.DataFrame, lineups: pd.DataFrame | None = None) -> pd.DataFrame:
    lu = load_lineups() if lineups is None else lineups
    out = pd.DataFrame(index=df.index, columns=COLUMNS, dtype=float)
    out["lineup_known"] = 0.0
    if lu.empty:
        return out[COLUMNS]
    sets = lu.groupby(["match_id", "side"])["player_id"].agg(frozenset)
    team_hist = lu.drop_duplicates(["match_id", "team_id"]).sort_values("kickoff_utc")
    prev_of: dict[tuple[str, int], str] = {}
    for tid, g in team_hist.groupby("team_id"):
        ids = g["match_id"].tolist()
        for a, b in zip(ids[1:], ids[:-1]):
            prev_of[(a, tid)] = b
    tsets = lu.groupby(["match_id", "team_id"])["player_id"].agg(frozenset)
    side_team = lu.drop_duplicates(["match_id", "side"]).set_index(["match_id", "side"])["team_id"]
    for i, mid in enumerate(df["match_id"].to_numpy()):
        if (mid, "home") in sets.index and (mid, "away") in sets.index:
            out.iloc[i, 0] = 1.0
            for j, side in enumerate(("home", "away"), start=1):
                tid = side_team[(mid, side)]
                prev = prev_of.get((mid, tid))
                if prev is not None:
                    out.iloc[i, j] = float(len(tsets[(mid, tid)] - tsets[(prev, tid)]))
    return out[COLUMNS]
