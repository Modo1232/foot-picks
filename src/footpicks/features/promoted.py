"""Groupe ``promo_`` : clubs promus et a priori bayésien de début de saison.

- ``promo_*_promoted`` : 1 si le club n'était pas dans ce championnat la saison précédente,
  0 sinon, NaN si la saison précédente est absente des données (1re saison).
- Forces « saison en cours » (tous lieux) rétrécies vers un a priori :
      force = (somme_saison + k × prior) / (n_saison + k)
  prior = moyenne historique par match des promus de CE championnat sur les saisons
  STRICTEMENT antérieures (repli : tous championnats ; puis moyenne du championnat) pour un promu,
  moyenne par équipe du championnat (365 j passés) sinon. Les premières journées sont donc tirées
  vers le niveau typique d'un promu, puis l'a priori s'efface quand n_saison grandit.
k identiques à ``ha_`` (buts 12, xG 5).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ._common import asof_window, prev_season_code, shrink, side_queries
from .home_away import K_GOALS, K_XG

log = logging.getLogger("footpicks.features.promoted")

_STATS = ["gf", "ga", "xgf", "xga"]
COLUMNS = [f"promo_{s}_{c}" for s in ("home", "away") for c in
           ("promoted", "att_g", "def_g", "att_xg", "def_xg", "n")] + ["promo_prior_hist_n"]


def promoted_flags(df: pd.DataFrame) -> pd.DataFrame:
    """(league, season, team) -> promoted ∈ {0, 1, NaN}."""
    teams = pd.concat([df[["league", "season", "home_team"]].set_axis(["league", "season", "team"], axis=1),
                       df[["league", "season", "away_team"]].set_axis(["league", "season", "team"], axis=1)])
    teams = teams.drop_duplicates()
    sets = teams.groupby(["league", "season"])["team"].agg(set).to_dict()
    flag = []
    for lg, s, t in teams.itertuples(index=False):
        prev = sets.get((lg, prev_season_code(s)))
        flag.append(np.nan if prev is None else float(t not in prev))
    teams["promoted"] = flag
    return teams.reset_index(drop=True)


def _hist_prior(tm: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Moyennes par match des promus sur les saisons antérieures, par (league, season)."""
    ev = tm.loc[tm["played"] > 0, ["league", "season", "team"] + _STATS].copy()
    for c in _STATS:
        ev[f"{c}_n"] = ev[c].notna().astype(float)
        ev[c] = ev[c].fillna(0.0)
    vals = _STATS + [f"{c}_n" for c in _STATS]
    ev = ev.merge(flags, on=["league", "season", "team"], how="left")
    ev = ev[ev["promoted"] == 1.0]
    all_ls = flags[["league", "season"]].drop_duplicates()
    per_ls = ev.groupby(["league", "season"])[vals].sum()
    per_ls = per_ls.reindex(pd.MultiIndex.from_frame(all_ls), fill_value=0.0).sort_index()
    # par championnat : cumul exclusif sur les saisons triées
    # (décalage plutôt que cumul - courant : (a + b) - b != a en flottant -> dépendrait de la saison en cours)
    excl = per_ls.groupby(level="league").cumsum().groupby(level="league").shift(1).fillna(0.0)
    # tous championnats : cumul exclusif par saison
    per_s = per_ls.groupby(level="season").sum().sort_index()
    pooled = per_s.cumsum().shift(1).fillna(0.0)
    out = pd.DataFrame(index=per_ls.index)
    for c in _STATS:
        own = np.where(excl[f"{c}_n"] > 0, excl[c] / excl[f"{c}_n"].replace(0, np.nan), np.nan)
        ps = pooled.reindex(per_ls.index.get_level_values("season"))
        pool = np.where(ps[f"{c}_n"].to_numpy() > 0,
                        ps[c].to_numpy() / ps[f"{c}_n"].replace(0, np.nan).to_numpy(), np.nan)
        out[f"prior_{c}"] = np.where(np.isnan(own), pool, own)
    out["hist_n"] = excl["gf_n"].to_numpy()
    return out.reset_index()


def compute(df: pd.DataFrame, tm: pd.DataFrame, lgm: pd.DataFrame) -> pd.DataFrame:
    flags = promoted_flags(df)
    hist = _hist_prior(tm, flags)
    key = df[["league", "season"]].merge(hist, on=["league", "season"], how="left")
    lg_team_g = ((lgm["_lg_hg"] + lgm["_lg_ag"]) / 2).to_numpy()
    lg_team_xg = ((lgm["_lg_hxg"] + lgm["_lg_axg"]) / 2).to_numpy()
    ev = tm.loc[tm["played"] > 0, ["team", "league", "season", "avail"] + _STATS]
    out = pd.DataFrame(index=df.index)
    for side in ("home", "away"):
        q = side_queries(df, side)
        f = q[["league", "season", "team"]].merge(flags, on=["league", "season", "team"], how="left")["promoted"]
        is_p = (f == 1.0).to_numpy()
        st = asof_window(ev, q, ["team", "league", "season"], _STATS, event_time="avail", query_time="cut")
        out[f"promo_{side}_promoted"] = f.to_numpy(dtype=float)
        for stat, name, k, lg in (("gf", "att_g", K_GOALS, lg_team_g), ("ga", "def_g", K_GOALS, lg_team_g),
                                  ("xgf", "att_xg", K_XG, lg_team_xg), ("xga", "def_xg", K_XG, lg_team_xg)):
            hp = key[f"prior_{stat}"].to_numpy(dtype=float)
            prior = np.where(is_p & ~np.isnan(hp), hp, lg)
            out[f"promo_{side}_{name}"] = shrink(st[stat], st[f"{stat}_n"], prior, k)
        out[f"promo_{side}_n"] = st["n_rows"].to_numpy()
    out["promo_prior_hist_n"] = key["hist_n"].to_numpy(dtype=float)
    return out[COLUMNS]
