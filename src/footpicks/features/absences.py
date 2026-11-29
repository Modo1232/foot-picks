"""Groupe ``abs_`` : absences (blessures, suspensions) annoncées par API-Football. RELEVÉ TARDIF UNIQUEMENT.

Source : tables ``af_injuries`` / ``af_fixtures`` / ``af_progress`` (aucun appel réseau ici).

RISQUE DE FUITE (point critique, v2) : API-Football ne fournit AUCUNE date de publication d'une
absence. Les listes historiques (2324, 2425) ont été téléchargées en novembre 2026 par
``injuries?league&season`` : c'est la liste FINALE du match, compilée au plus tard le jour du match
(et peut-être retouchée après). Rien ne garantit qu'elle était connue au relevé du vendredi 12:00
(``info_cutoff``). On la traite donc comme connue seulement « au jour du match » : ce groupe est
dans ``LATE_FEATURE_GROUPS`` (comme ``mktmove_``), jamais dans le scénario principal du vendredi.

Temps de jeu : aucune minute ni aucune compo historique (compos : 0 %) -> pas de pondération par le
temps de jeu habituel ; un proxy (ex. notoriété) serait inventé. On fait un COMPTAGE simple, séparé :
* ``abs_{side}_missing`` : joueurs « Missing Fixture » (blessés + suspendus + autres absents) ;
* ``abs_{side}_susp`` : dont suspensions (raisons ``Yellow Cards``, ``Red Card``, ``Suspended``) ;
* ``abs_{side}_quest`` : joueurs « Questionable » (incertains) ;
* ``abs_{side}_new`` : absents qui n'étaient PAS dans la liste du match précédent de l'équipe
  (une absence longue est déjà dans la forme / Dixon-Coles ; la nouvelle est l'information) ;
  NaN si le match précédent n'est pas couvert ;
* ``abs_diff_missing`` = domicile - extérieur ; ``abs_covered`` = 1 si le match est couvert.
Couverture : match apparié à API-Football ET blessures récupérées pour son championnat-saison
(``af_progress``), ou blessures relevées par date (saison en cours). Non couvert -> comptes NaN,
``abs_covered`` = 0 (jamais 0 absent « par défaut »). Historique : 2324 (sauf SA) et 2425, soit
~15,6 % des matchs 1516-2526 ; 2223 : 0 % (aucune sélection possible sur 2223).
"""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.features.absences")

SUSP_REASONS = frozenset({"Yellow Cards", "Red Card", "Suspended"})
AVAILABLE_AT = "match_day"  # pas avant le jour du match : scénario « relevé tardif » seulement

COLUMNS = [f"abs_{side}_{k}" for side in ("home", "away") for k in ("missing", "susp", "quest", "new")] + [
    "abs_diff_missing", "abs_covered"]


@dataclass
class AfData:
    """Données API-Football nécessaires : une ligne par match apparié, une ligne par absence."""

    fixtures: pd.DataFrame  # match_id, fixture_id, kickoff_utc, home_id, away_id, covered (bool)
    injuries: pd.DataFrame  # fixture_id, team_id, player_id, type, reason

    @staticmethod
    def empty() -> "AfData":
        return AfData(pd.DataFrame(columns=["match_id", "fixture_id", "kickoff_utc", "home_id", "away_id", "covered"]),
                      pd.DataFrame(columns=["fixture_id", "team_id", "player_id", "type", "reason"]))


def load_af(db_path: str | Path | None = None) -> AfData:
    """Lit les tables af_* de la base (vide si la base ou les tables manquent)."""
    from footpicks.config import path_of

    p = Path(db_path) if db_path else path_of("db")
    if not p.exists():
        return AfData.empty()
    with sqlite3.connect(p) as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"af_fixtures", "af_injuries", "af_progress"} <= names:
            return AfData.empty()
        fx = pd.read_sql_query(
            "SELECT f.fixture_id, f.match_id, f.league, f.season, f.kickoff_utc, f.home_id, f.away_id, "
            "EXISTS(SELECT 1 FROM af_progress p WHERE p.league = f.league AND p.season = f.season "
            "AND p.step = 'injuries' AND p.status = 'done') AS season_done, "
            "EXISTS(SELECT 1 FROM af_injuries i WHERE i.fixture_id = f.fixture_id) AS has_rows "
            "FROM af_fixtures f WHERE f.match_id IS NOT NULL", con)
        inj = pd.read_sql_query("SELECT fixture_id, team_id, player_id, type, reason FROM af_injuries", con)
    con.close()
    fx["covered"] = (fx["season_done"].astype(bool) | fx["has_rows"].astype(bool))
    return AfData(fx[["match_id", "fixture_id", "kickoff_utc", "home_id", "away_id", "covered"]], inj)


def _team_counts(inj: pd.DataFrame) -> pd.DataFrame:
    """Comptes par (fixture_id, team_id)."""
    if inj.empty:
        return pd.DataFrame(columns=["missing", "susp", "quest"]).rename_axis(["fixture_id", "team_id"])
    i = inj.drop_duplicates(["fixture_id", "team_id", "player_id"])
    miss = i["type"].eq("Missing Fixture")
    g = pd.DataFrame({"fixture_id": i["fixture_id"], "team_id": i["team_id"], "missing": miss.astype(float),
                      "susp": (miss & i["reason"].isin(SUSP_REASONS)).astype(float),
                      "quest": i["type"].eq("Questionable").astype(float)})
    return g.groupby(["fixture_id", "team_id"])[["missing", "susp", "quest"]].sum()


def _new_counts(fx: pd.DataFrame, inj: pd.DataFrame) -> pd.Series:
    """Absents (Missing Fixture) non listés au match précédent (couvert) de la même équipe.

    Le match précédent est antérieur au match courant (ordre des coups d'envoi) : sa liste est
    connue au jour du match courant. NaN si le match précédent n'existe pas ou n'est pas couvert.
    """
    side = pd.concat([fx[["fixture_id", "kickoff_utc", "covered"]].assign(team_id=fx["home_id"]),
                      fx[["fixture_id", "kickoff_utc", "covered"]].assign(team_id=fx["away_id"])], ignore_index=True)
    side = side.sort_values(["team_id", "kickoff_utc", "fixture_id"], kind="stable")
    side["prev_fx"] = side.groupby("team_id")["fixture_id"].shift(1)
    side["prev_cov"] = side.groupby("team_id")["covered"].shift(1)
    miss = inj[inj["type"].eq("Missing Fixture")]
    sets = miss.groupby(["fixture_id", "team_id"])["player_id"].agg(lambda s: frozenset(s)).to_dict()
    out = []
    for fid, tid, cov, pfid, pcov in side[["fixture_id", "team_id", "covered", "prev_fx", "prev_cov"]].itertuples(index=False):
        if not cov or pd.isna(pfid) or not bool(pcov):
            out.append(np.nan)
            continue
        cur = sets.get((fid, tid), frozenset())
        prev = sets.get((int(pfid), tid), frozenset())
        out.append(float(len(cur - prev)))
    return pd.Series(out, index=pd.MultiIndex.from_arrays([side["fixture_id"], side["team_id"]]))


def compute(df: pd.DataFrame, af: AfData | None = None) -> pd.DataFrame:
    """Features ``abs_`` alignées sur ``df`` (préparé par ``_common.prepare``)."""
    af = load_af() if af is None else af
    out = pd.DataFrame(index=df.index, columns=COLUMNS, dtype=float)
    out["abs_covered"] = 0.0
    if af.fixtures.empty:
        return out[COLUMNS]
    fx = af.fixtures.drop_duplicates("match_id").copy()
    fx["fixture_id"] = fx["fixture_id"].astype(int)
    counts = _team_counts(af.injuries)
    new = _new_counts(af.fixtures.assign(fixture_id=af.fixtures["fixture_id"].astype(int)), af.injuries)
    pos = pd.Series(np.arange(len(df)), index=df["match_id"].to_numpy())
    fx = fx[fx["match_id"].isin(pos.index)]
    rows = pos.loc[fx["match_id"]].to_numpy()
    cov = fx["covered"].astype(bool).to_numpy()
    out.iloc[rows, out.columns.get_loc("abs_covered")] = cov.astype(float)
    for side in ("home", "away"):
        key = pd.MultiIndex.from_arrays([fx["fixture_id"].to_numpy(), fx[f"{side}_id"].to_numpy()])
        c = counts.reindex(key).fillna(0.0)
        for k in ("missing", "susp", "quest"):
            out.iloc[rows, out.columns.get_loc(f"abs_{side}_{k}")] = np.where(cov, c[k].to_numpy(), np.nan)
        out.iloc[rows, out.columns.get_loc(f"abs_{side}_new")] = np.where(cov, new.reindex(key).to_numpy(), np.nan)
    out["abs_diff_missing"] = out["abs_home_missing"] - out["abs_away_missing"]
    return out[COLUMNS]
