"""Bet value: implied probabilities, bookmaker margin removal, edge, EV, Kelly stake.

For one selection with model probability p and decimal odds o:
- raw implied probability   = 1 / o           (includes the bookmaker margin)
- fair implied probability  = devigged 1 / o  (margin removed across all outcomes of the market)
- edge                      = p - fair implied probability
- expected value (EV)       = p * o - 1       (expected profit per 1 EUR staked)
- full Kelly fraction       = (p * o - 1) / (o - 1) = EV / (o - 1), 0 if EV <= 0
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def overround(odds: list[float]) -> float:
    """Bookmaker margin of a market: sum(1/o) - 1 (e.g. 0.06 = 6 %)."""
    return float(sum(1 / o for o in odds) - 1)


def devig(odds: list[float], method: str = "power", total: float = 1.0) -> np.ndarray:
    """Fair probabilities of a complete market (all outcomes), margin removed.

    `total` is what the fair probabilities must sum to: 1 for a partition (1X2, over/under...),
    2 for double chance (1X + 12 + X2 count every outcome twice).

    proportional: p_i = (1/o_i) / sum(1/o_j). Simple, but over-rates long shots.
    power       : p_i = (1/o_i)^k with k such that sum p_i = 1. Accounts for the favourite-longshot
                  bias (bookmakers put more margin on long shots), so it is the default.
    """
    q = 1 / np.asarray(odds, dtype=float)
    if method == "proportional" or q.sum() <= total or total != 1.0:
        return q / q.sum() * total  # double chance: proportional only (overlapping outcomes)
    f = lambda k: (q ** k).sum() - 1  # noqa: E731
    if f(100.0) > 0:  # extreme prices (e.g. 1.01): power method undefined, fall back
        return q / q.sum()
    return q ** brentq(f, 1.0, 100.0)


def expected_value(p: float, o: float) -> float:
    return p * o - 1


def kelly_fraction(p: float, o: float) -> float:
    """Full Kelly fraction of the bankroll. Never negative: no edge, no bet."""
    if o <= 1:
        return 0.0
    return max(0.0, (p * o - 1) / (o - 1))


def confidence(edge: float, n_hist_min: float, calibrated: bool, o: float) -> str:
    """Rough confidence label. It is NOT a probability of winning.

    'high' needs a large edge, at least 20 past matches for both teams, calibrated
    probabilities and moderate odds (model error grows with the odds).
    """
    score = 0
    score += edge >= 0.03
    score += edge >= 0.06
    score += n_hist_min >= 20
    score += calibrated
    score += o <= 2.5
    return "high" if score >= 5 else "medium" if score >= 3 else "low"
