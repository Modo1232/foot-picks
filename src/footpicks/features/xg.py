"""Groupe ``xg_`` : forces xG (Understat). PRÊT MAIS NON TESTÉ : xG à 0 % (Understat en maintenance).

Tant que ``home_xg`` / ``away_xg`` sont NULL, toutes les colonnes valent NaN (``xg_*_n`` = 0) :
un modèle ne peut rien en tirer et aucune conclusion n'est possible sur l'apport des xG.
Même horloge que ``form_`` : seuls les matchs terminés avant ``info_cutoff`` (``avail`` < ``cut``).

* ``xg_{side}_for`` / ``xg_{side}_against`` : xG pour / contre, moyenne pondérée dans le temps
  (demi-vie ``HALF_LIFE_DAYS``), tous lieux confondus ;
* ``xg_{side}_n`` : nombre de matchs passés avec xG parmi les 10 derniers (couverture) ;
* ``xg_diff`` : (for - against) domicile - (for - against) extérieur.
"""
from __future__ import annotations

import logging

import pandas as pd

from ._common import asof_window, ratio, side_queries

log = logging.getLogger("footpicks.features.xg")

HALF_LIFE_DAYS = 90.0
COLUMNS = [f"xg_{side}_{k}" for side in ("home", "away") for k in ("for", "against", "n")] + ["xg_diff"]


def compute(df: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    ev = tm.loc[tm["played"] > 0, ["team", "avail", "xgf", "xga"]]
    out = pd.DataFrame(index=df.index)
    for side in ("home", "away"):
        q = side_queries(df, side)
        st = asof_window(ev, q, ["team"], ["xgf", "xga"], ewm_half_life=HALF_LIFE_DAYS, event_time="avail", query_time="cut")
        out[f"xg_{side}_for"] = ratio(st["xgf"], st["xgf_n"])
        out[f"xg_{side}_against"] = ratio(st["xga"], st["xga_n"])
        last = asof_window(ev, q, ["team"], ["xgf"], window=10, event_time="avail", query_time="cut")
        out[f"xg_{side}_n"] = last["xgf_n"].to_numpy()
    out["xg_diff"] = (out["xg_home_for"] - out["xg_home_against"]) - (out["xg_away_for"] - out["xg_away_against"])
    return out[COLUMNS]
