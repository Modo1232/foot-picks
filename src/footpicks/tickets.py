"""From probabilities and odds to tickets: value selections, singles and accumulators (combos).

Honesty rules enforced here:
- a selection is evaluated only if the WHOLE market is priced (needed to remove the margin);
- combos use at most one leg per match (same-match correlation is not modelled);
- combo probability = product of leg probabilities, which assumes independence between
  DIFFERENT matches (reasonable, but not exact: same-day weather, referee trends...);
- every ticket shows its probability of LOSING; no ticket is ever labelled safe;
- selecting legs because their EV looks high creates a winner's-curse bias: the true EV of the
  chosen legs is on average lower than displayed. The minimum EV thresholds are a partial guard.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .markets import MARKETS, label
from .risk import RiskManager
from .value import confidence, devig, expected_value, kelly_fraction, overround


def evaluate_selections(preds: pd.DataFrame, odds: pd.DataFrame, info: pd.DataFrame,
                        devig_method: str = "power", calibrated: bool = True) -> pd.DataFrame:
    """One row per priced selection with p, odds, implied probabilities, edge, EV, Kelly.

    preds: match_id, market, selection, p     (model probabilities)
    odds : match_id, market, selection, odds  (one bookmaker price per selection)
    info : indexed by match_id, columns home, away, date + optional context
           (elo_diff, gf5_h, gf5_a, n_hist_home, n_hist_away) used for the explanation.
    """
    rows = []
    pmap = preds.set_index(["match_id", "market", "selection"])["p"].to_dict()
    for (mid, mk), grp in odds.groupby(["match_id", "market"]):
        sels = MARKETS.get(mk)
        if sels is None or set(grp["selection"]) != set(sels) or mid not in info.index:
            continue  # incomplete market: margin cannot be removed -> no value computed
        grp = grp.set_index("selection").loc[list(sels)]
        fair = devig(grp["odds"].tolist(), devig_method, total=2.0 if mk == "DC" else 1.0)
        margin = overround(grp["odds"].tolist())
        ctx = info.loc[mid]
        for sel, o, pf in zip(sels, grp["odds"], fair):
            if (mid, mk, sel) not in pmap:
                continue
            p = float(pmap[(mid, mk, sel)])
            edge = p - pf
            n_hist = min(ctx.get("n_hist_home", np.nan), ctx.get("n_hist_away", np.nan))
            rows.append({
                "match_id": mid, "date": ctx["date"], "home": ctx["home"], "away": ctx["away"],
                "market": mk, "selection": sel, "label": label(mk, sel, ctx["home"], ctx["away"]),
                "p": p, "odds": float(o), "implied_raw": 1 / o, "implied_fair": pf,
                "margin": margin, "edge": edge, "ev": expected_value(p, o),
                "kelly": kelly_fraction(p, o),
                "confidence": confidence(edge, n_hist if pd.notna(n_hist) else 0, calibrated, o),
                "reason": explain(p, pf, ctx),
            })
    return pd.DataFrame(rows)


def explain(p: float, fair: float, ctx: pd.Series) -> str:
    """One sentence on why a selection is proposed."""
    parts = [f"model {p:.0%} vs bookmaker {fair:.0%} without margin ({p - fair:+.1%})"]
    if pd.notna(ctx.get("elo_diff", np.nan)):
        parts.append(f"Elo gap {ctx['elo_diff']:+.0f}")
    if pd.notna(ctx.get("gf5_h", np.nan)) and pd.notna(ctx.get("gf5_a", np.nan)):
        parts.append(f"goals scored last 5: {ctx['gf5_h']:.1f} vs {ctx['gf5_a']:.1f}")
    return "; ".join(parts) + "."


def _filter_odds(sel: pd.DataFrame, vcfg: dict) -> pd.DataFrame:
    """Odds within range AND edge not suspiciously large.

    An edge above `max_edge` (e.g. model 31 % vs bookmaker 13 %) is far more often a model error
    (injury, transfer, missing information) than a gift from the bookmaker: such selections are
    excluded, never amplified.
    """
    ok = (sel["odds"] >= vcfg["min_odds_leg"]) & (sel["odds"] <= vcfg["max_odds_leg"])
    return sel[ok & (sel["edge"] <= vcfg["max_edge"])]


def pick_singles(sel: pd.DataFrame, risk: RiskManager, vcfg: dict, max_n: int = 3) -> list[dict]:
    """Singles with EV above the threshold, best expected log-growth first, one per match."""
    if sel.empty or risk.blocked():
        return []
    c = _filter_odds(sel, vcfg)
    c = c[c["ev"] > vcfg["min_ev_single"]].sort_values("ev", ascending=False)
    c = c.drop_duplicates("match_id")
    out = []
    for _, r in c.head(max_n).iterrows():
        stake = risk.stake_single(r["p"], r["odds"])
        if stake <= 0:
            continue
        risk.commit(stake)
        out.append(_ticket([r], stake, kind="single"))
    return out


def build_combos(sel: pd.DataFrame, risk: RiskManager, vcfg: dict, ccfg: dict,
                 max_pool: int = 10) -> list[dict]:
    """Accumulators of min_legs..max_legs legs, from DIFFERENT matches, positive EV only.

    Candidates are ranked by expected log-growth of the bankroll with their Kelly stake, which
    penalises long, very unlikely combos better than raw EV would. Proposed combos share no leg
    (diversification: one bad leg cannot sink every ticket).
    """
    if sel.empty or risk.blocked():
        return []
    legs = _filter_odds(sel, vcfg)
    legs = legs[legs["ev"] > vcfg["min_ev_leg"]].sort_values("ev", ascending=False)
    if not ccfg.get("allow_same_match", False):
        legs = legs.drop_duplicates("match_id")
    legs = legs.head(max_pool).reset_index(drop=True)
    cands = []
    for n in range(ccfg["min_legs"], ccfg["max_legs"] + 1):
        for idx in combinations(range(len(legs)), n):
            sub = legs.iloc[list(idx)]
            if sub["match_id"].duplicated().any():
                continue
            p, o = float(sub["p"].prod()), float(sub["odds"].prod())
            ev = p * o - 1
            if ev <= vcfg["min_ev_combo"]:
                continue
            f = 0.25 * kelly_fraction(p, o)
            growth = p * np.log1p(f * (o - 1)) + (1 - p) * np.log1p(-f)
            cands.append((growth, idx, p, o))
    cands.sort(key=lambda c: -c[0])
    used: set[int] = set()
    out = []
    for growth, idx, p, o in cands:
        if len(out) >= ccfg["max_combos_per_day"] or risk.blocked():
            break
        if used & set(idx):
            continue
        stake = risk.stake_combo(p, o)
        if stake <= 0:
            continue
        risk.commit(stake)
        used |= set(idx)
        out.append(_ticket([legs.iloc[i] for i in idx], stake, kind="combo"))
    return out


def risk_level(p_loss: float) -> str:
    """Risk label from the probability of losing the ticket. There is no 'safe' level."""
    if p_loss < 0.35:
        return "moderate"
    if p_loss < 0.60:
        return "high"
    if p_loss < 0.85:
        return "very high"
    return "extreme"


def _ticket(legs: list[pd.Series], stake: float, kind: str) -> dict:
    p = float(np.prod([l["p"] for l in legs]))
    o = float(np.prod([l["odds"] for l in legs]))
    warnings = ["Probabilities are model estimates and can be wrong."]
    if kind == "combo":
        warnings.append("Legs assumed independent (different matches). Bookmaker margin is paid on every leg.")
    return {
        "kind": kind,
        "legs": [{k: l[k] for k in ("match_id", "date", "home", "away", "market", "selection",
                                    "label", "p", "odds", "implied_fair", "edge", "ev",
                                    "confidence", "reason")} for l in legs],
        "p_win": p, "p_loss": 1 - p, "odds": o, "ev": p * o - 1,
        "stake": stake, "potential_return": stake * o,
        "expected_profit": stake * (p * o - 1),
        "risk": risk_level(1 - p), "warnings": warnings,
    }
