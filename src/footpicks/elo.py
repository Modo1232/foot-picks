"""Elo ratings for football, computed strictly in time order.

The rating recorded for a match is the rating BEFORE that match. All matches of a given date are
rated first and only then updated, so no match sees a result from the same day. Results from
earlier days do update later ratings, as they would in real life.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def expected_home(r_home: float, r_away: float, home_adv: float) -> float:
    """Elo expected score of the home team (win = 1, draw = 0.5)."""
    return 1.0 / (1.0 + 10 ** (-(r_home + home_adv - r_away) / 400.0))


def compute_elo(matches: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0,
                init: float = 1500.0) -> pd.DataFrame:
    """Return a DataFrame indexed like `matches` with pre-match ratings elo_home, elo_away.

    Unplayed matches (NaN goals) get pre-match ratings but never update anything.
    Goal-difference multiplier (World Football Elo style) makes big wins count a bit more.
    """
    ratings: dict[str, float] = {}
    out = np.full((len(matches), 2), np.nan)
    order = matches.sort_values("date", kind="stable")
    for _, day in order.groupby("date", sort=True):
        updates: dict[str, float] = {}
        for idx, r in day.iterrows():
            rh, ra = ratings.get(r.home, init), ratings.get(r.away, init)
            pos = matches.index.get_loc(idx)
            out[pos] = rh, ra
            if pd.isna(r.hg):
                continue
            score = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
            gd = abs(r.hg - r.ag)
            mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
            delta = k * mult * (score - expected_home(rh, ra, home_adv))
            updates[r.home] = updates.get(r.home, 0.0) + delta
            updates[r.away] = updates.get(r.away, 0.0) - delta
        for team, d in updates.items():  # applied after the whole day: no same-day leakage
            ratings[team] = ratings.get(team, init) + d
    return pd.DataFrame(out, index=matches.index, columns=["elo_home", "elo_away"])
