"""Groupe ``ha_`` : forces attaque/défense séparées domicile / extérieur et avantage du terrain propre.

Pour chaque équipe, on prend ses ``HA_WINDOW`` derniers matchs à domicile (resp. à l'extérieur)
dont le résultat est connu au relevé des cotes du match (toutes saisons confondues, même championnat ou non), et on rétrécit
la moyenne vers la moyenne du championnat (``lg_``, 365 j passés) :

    force = (somme + k × moyenne_championnat) / (n + k)      (poids n / (n + k) sur l'équipe)

Choix de k (≈ variance intra-équipe / variance inter-équipes du taux par match) :
- buts : variance de Poisson ≈ 1,4 par match, écart-type inter-équipes ≈ 0,35 -> k ≈ 12 ;
- xG : bruit par match ≈ 0,5² , même dispersion inter-équipes -> k ≈ 5 ;
- avantage du terrain propre (différence de buts domicile - extérieur) : très bruité, la
  littérature trouve peu de variation réelle entre équipes -> k = 40 (n effectif = moyenne
  harmonique de n_dom et n_ext), rétréci vers l'avantage moyen du championnat.
``ha_*_lambda_*`` : buts attendus multiplicatifs (type Maher) = attaque × défense adverse / moyenne.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ._common import asof_window, shrink, side_queries

log = logging.getLogger("footpicks.features.home_away")

HA_WINDOW = 19
K_GOALS = 12.0
K_XG = 5.0
K_ADV = 40.0

COLUMNS = [
    "ha_home_att_g", "ha_home_def_g", "ha_home_att_xg", "ha_home_def_xg",
    "ha_away_att_g", "ha_away_def_g", "ha_away_att_xg", "ha_away_def_xg",
    "ha_home_adv_g", "ha_home_adv_xg", "ha_away_adv_g", "ha_away_adv_xg",
    "ha_lambda_home_g", "ha_lambda_away_g", "ha_lambda_home_xg", "ha_lambda_away_xg",
    "ha_home_n", "ha_away_n",
]

_STATS = ["gf", "ga", "xgf", "xga"]


def _venue_stats(tm: pd.DataFrame, df: pd.DataFrame, side: str, at_home: bool) -> pd.DataFrame:
    ev = tm.loc[tm["played"] > 0, ["team", "is_home", "avail"] + _STATS]
    q = side_queries(df, side, is_home=at_home)
    return asof_window(ev, q, ["team", "is_home"], _STATS, window=HA_WINDOW, event_time="avail", query_time="cut")


def compute(df: pd.DataFrame, tm: pd.DataFrame, lgm: pd.DataFrame) -> pd.DataFrame:
    lg_hg, lg_ag = lgm["_lg_hg"].to_numpy(), lgm["_lg_ag"].to_numpy()
    lg_hxg, lg_axg = lgm["_lg_hxg"].to_numpy(), lgm["_lg_axg"].to_numpy()
    out = pd.DataFrame(index=df.index)
    hh = _venue_stats(tm, df, "home", True)    # équipe à domicile, ses matchs à domicile
    ha = _venue_stats(tm, df, "home", False)   # équipe à domicile, ses matchs à l'extérieur
    aa = _venue_stats(tm, df, "away", False)   # équipe à l'extérieur, ses matchs à l'extérieur
    ah = _venue_stats(tm, df, "away", True)    # équipe à l'extérieur, ses matchs à domicile

    out["ha_home_att_g"] = shrink(hh["gf"], hh["gf_n"], lg_hg, K_GOALS)
    out["ha_home_def_g"] = shrink(hh["ga"], hh["ga_n"], lg_ag, K_GOALS)
    out["ha_home_att_xg"] = shrink(hh["xgf"], hh["xgf_n"], lg_hxg, K_XG)
    out["ha_home_def_xg"] = shrink(hh["xga"], hh["xga_n"], lg_axg, K_XG)
    out["ha_away_att_g"] = shrink(aa["gf"], aa["gf_n"], lg_ag, K_GOALS)
    out["ha_away_def_g"] = shrink(aa["ga"], aa["ga_n"], lg_hg, K_GOALS)
    out["ha_away_att_xg"] = shrink(aa["xgf"], aa["xgf_n"], lg_axg, K_XG)
    out["ha_away_def_xg"] = shrink(aa["xga"], aa["xga_n"], lg_hxg, K_XG)

    def adv(home: pd.DataFrame, away: pd.DataFrame, f: str, a: str, prior: np.ndarray) -> np.ndarray:
        nh, na = home[f"{f}_n"].to_numpy(), away[f"{f}_n"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            gd_h = np.where(nh > 0, (home[f] - home[a]).to_numpy() / nh, 0.0)
            gd_a = np.where(na > 0, (away[f] - away[a]).to_numpy() / na, 0.0)
            n_eff = np.where((nh > 0) & (na > 0), 2.0 * nh * na / (nh + na), 0.0)
        return shrink((gd_h - gd_a) * n_eff, n_eff, prior, K_ADV)

    # avantage moyen du championnat sur l'écart dom-ext d'une équipe = 2 × (buts dom - buts ext)
    prior_g = 2.0 * (lg_hg - lg_ag)
    prior_xg = 2.0 * (lg_hxg - lg_axg)
    out["ha_home_adv_g"] = adv(hh, ha, "gf", "ga", prior_g)
    out["ha_home_adv_xg"] = adv(hh, ha, "xgf", "xga", prior_xg)
    out["ha_away_adv_g"] = adv(ah, aa, "gf", "ga", prior_g)
    out["ha_away_adv_xg"] = adv(ah, aa, "xgf", "xga", prior_xg)

    with np.errstate(divide="ignore", invalid="ignore"):
        out["ha_lambda_home_g"] = out["ha_home_att_g"] * out["ha_away_def_g"] / lg_hg
        out["ha_lambda_away_g"] = out["ha_away_att_g"] * out["ha_home_def_g"] / lg_ag
        out["ha_lambda_home_xg"] = out["ha_home_att_xg"] * out["ha_away_def_xg"] / lg_hxg
        out["ha_lambda_away_xg"] = out["ha_away_att_xg"] * out["ha_home_def_xg"] / lg_axg
    out["ha_home_n"] = hh["n_rows"].to_numpy()
    out["ha_away_n"] = aa["n_rows"].to_numpy()
    return out[COLUMNS]
