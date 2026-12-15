"""Betting markets: names, settlement and probabilities derived from a score matrix.

Every market is a (market, selection) pair, e.g. ("1X2", "H") or ("OU2.5", "O").
Only half-goal lines are supported (OU1.5/2.5/3.5, AH -1.5/-0.5/+0.5/+1.5) so that no bet can
"push" (be refunded). Whole and quarter Asian lines would need push handling: not implemented.
"""
from __future__ import annotations

import numpy as np

MARKETS: dict[str, tuple[str, ...]] = {
    "1X2": ("H", "D", "A"),
    "DC": ("1X", "12", "X2"),
    "OU1.5": ("O", "U"),
    "OU2.5": ("O", "U"),
    "OU3.5": ("O", "U"),
    "BTTS": ("Y", "N"),
    "AH-1.5": ("H", "A"),   # line is the HOME handicap: home -1.5 vs away +1.5
    "AH-0.5": ("H", "A"),
    "AH+0.5": ("H", "A"),
    "AH+1.5": ("H", "A"),
}


def label(market: str, selection: str, home: str, away: str) -> str:
    """Human-readable label of a selection."""
    if market == "1X2":
        return {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}[selection]
    if market == "DC":
        return {"1X": f"{home} or draw", "12": "No draw", "X2": f"{away} or draw"}[selection]
    if market.startswith("OU"):
        return f"{'Over' if selection == 'O' else 'Under'} {market[2:]} goals"
    if market == "BTTS":
        return "Both teams score" if selection == "Y" else "Not both teams score"
    if market.startswith("AH"):
        line = float(market[2:])
        if selection == "H":
            return f"{home} {line:+g} (Asian handicap)"
        return f"{away} {-line:+g} (Asian handicap)"
    raise ValueError(market)


def settle(market: str, selection: str, hg: int, ag: int) -> bool:
    """True if the selection wins given the final score (hg, ag)."""
    total, diff = hg + ag, hg - ag
    if market == "1X2":
        return {"H": diff > 0, "D": diff == 0, "A": diff < 0}[selection]
    if market == "DC":
        return {"1X": diff >= 0, "12": diff != 0, "X2": diff <= 0}[selection]
    if market.startswith("OU"):
        line = float(market[2:])
        return total > line if selection == "O" else total < line
    if market == "BTTS":
        both = hg > 0 and ag > 0
        return both if selection == "Y" else not both
    if market.startswith("AH"):
        line = float(market[2:])
        return (diff + line > 0) if selection == "H" else (diff + line < 0)
    raise ValueError(market)


def probs_from_matrix(m: np.ndarray) -> dict[tuple[str, str], float]:
    """All market probabilities from a score matrix m[i, j] = P(home i goals, away j goals)."""
    n = m.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    diff, total = i - j, i + j
    p = lambda mask: float(m[mask].sum())  # noqa: E731
    out: dict[tuple[str, str], float] = {}
    h, d, a = p(diff > 0), p(diff == 0), p(diff < 0)
    out.update({("1X2", "H"): h, ("1X2", "D"): d, ("1X2", "A"): a})
    out.update({("DC", "1X"): h + d, ("DC", "12"): h + a, ("DC", "X2"): d + a})
    for line in (1.5, 2.5, 3.5):
        over = p(total > line)
        out[(f"OU{line}", "O")], out[(f"OU{line}", "U")] = over, 1 - over
    btts = p((i > 0) & (j > 0))
    out[("BTTS", "Y")], out[("BTTS", "N")] = btts, 1 - btts
    for line in (-1.5, -0.5, 0.5, 1.5):
        home_cover = p(diff + line > 0)
        out[(f"AH{line:+g}", "H")], out[(f"AH{line:+g}", "A")] = home_cover, 1 - home_cover
    return out


def probs_from_1x2(ph: float, pd: float, pa: float) -> dict[tuple[str, str], float]:
    """1X2 and markets that depend only on 1X2 (double chance, AH +-0.5)."""
    return {
        ("1X2", "H"): ph, ("1X2", "D"): pd, ("1X2", "A"): pa,
        ("DC", "1X"): ph + pd, ("DC", "12"): ph + pa, ("DC", "X2"): pd + pa,
        ("AH-0.5", "H"): ph, ("AH-0.5", "A"): pd + pa,
        ("AH+0.5", "H"): ph + pd, ("AH+0.5", "A"): pa,
    }
