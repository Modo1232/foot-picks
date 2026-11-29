"""Groupe ``form_`` : forme récente (tous lieux confondus).

Pour chaque équipe : moyennes par match des buts pour/contre, xG pour/contre et points sur les 5 et
10 derniers matchs dont le résultat est connu au relevé des cotes du match (``footpicks.clock``), et moyenne exponentielle pondérée par le temps
(poids 2^(-Δjours / FORM_HALF_LIFE_DAYS)). La fenêtre traverse les fins de saison ; la pause estivale
fait naturellement décroître les poids de la moyenne exponentielle.
"""
from __future__ import annotations

import logging

import pandas as pd

from ._common import asof_window, ratio, side_queries

log = logging.getLogger("footpicks.features.form")

WINDOWS = (5, 10)
FORM_HALF_LIFE_DAYS = 60.0
_STATS = ["gf", "ga", "xgf", "xga", "pts"]


def columns() -> list[str]:
    tags = [f"l{w}" for w in WINDOWS] + ["ewm"]
    return [f"form_{side}_{s}_{t}" for side in ("home", "away") for t in tags for s in _STATS]


COLUMNS = columns()


def compute(df: pd.DataFrame, tm: pd.DataFrame, half_life_days: float = FORM_HALF_LIFE_DAYS) -> pd.DataFrame:
    ev = tm.loc[tm["played"] > 0, ["team", "avail"] + _STATS]
    out = pd.DataFrame(index=df.index)
    for side in ("home", "away"):
        q = side_queries(df, side)
        specs: list[tuple[str, dict]] = [(f"l{w}", {"window": w}) for w in WINDOWS]
        specs.append(("ewm", {"ewm_half_life": half_life_days}))
        for tag, kw in specs:
            st = asof_window(ev, q, ["team"], _STATS, event_time="avail", query_time="cut", **kw)
            for s in _STATS:
                out[f"form_{side}_{s}_{tag}"] = ratio(st[s], st[f"{s}_n"])
    return out[COLUMNS]
