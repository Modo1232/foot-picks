"""Honest backtest: walk-forward predictions + day-by-day betting simulation with the SAME rules
as the live tool (risk manager, thresholds, combos).

Reported:
- 1X2 log loss and Brier score of every model vs the bookmaker's own margin-free probabilities;
- calibration table (predicted vs observed frequency);
- simulated betting: number of tickets, hit rate, ROI with a bootstrap 95 % interval, max drawdown;
- two naive baselines that show the price of the bookmaker margin:
  * "favourite flat"  : 1 EUR on the 1X2 favourite of every match;
  * "favourite combo3": 1 EUR on a 3-leg combo of the three shortest favourites of the day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .markets import settle
from .pipeline import walk_forward
from .risk import RiskManager
from .tickets import build_combos, evaluate_selections, pick_singles
from .value import devig


def log_loss_1x2(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


def brier_1x2(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(((p - onehot) ** 2).sum(axis=1)))


def market_1x2(odds: pd.DataFrame, method: str) -> pd.DataFrame:
    """Bookmaker margin-free 1X2 probabilities per match."""
    o = odds[odds["market"] == "1X2"].pivot_table(index="match_id", columns="selection", values="odds")
    o = o.dropna(subset=["H", "D", "A"])
    fair = np.vstack([devig(r, method) for r in o[["H", "D", "A"]].to_numpy()])
    raw = o[["H", "D", "A"]].add_prefix("o_")
    return pd.DataFrame(fair, index=o.index, columns=["mk_H", "mk_D", "mk_A"]).join(raw)


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Pooled over H/D/A: mean predicted probability vs observed frequency per bin."""
    flat_p = p.ravel()
    flat_y = np.eye(3)[y].ravel()
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(flat_p, edges) - 1, 0, bins - 1)
    df = pd.DataFrame({"bin": b, "p": flat_p, "y": flat_y})
    t = df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    t.index = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in t.index]
    return t


def max_drawdown(curve: np.ndarray) -> float:
    """Largest peak-to-trough fall, as a fraction of the peak."""
    peak = np.maximum.accumulate(curve)
    return float(np.max((peak - curve) / peak)) if len(curve) else 0.0


def bootstrap_roi(stakes: np.ndarray, profits: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(stakes) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stakes), (n, len(stakes)))
    rois = profits[idx].sum(axis=1) / stakes[idx].sum(axis=1)
    return float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))


def run_backtest(matches: pd.DataFrame, odds: pd.DataFrame, cfg: dict, verbose: bool = True) -> dict:
    if verbose:
        print("Walk-forward predictions (refit every week, no future data)...")
    preds, wide, feats = walk_forward(matches, cfg)
    played = wide.dropna(subset=["hg"]).copy()
    y = np.where(played["hg"] > played["ag"], 0, np.where(played["hg"] == played["ag"], 1, 2))
    mk = market_1x2(odds, cfg["value"]["devig_method"])
    res: dict = {"n_matches": len(played)}

    # ---------- probabilistic metrics on matches where every model and the market exist ------
    cols = {"Dixon-Coles": ["dc_H", "dc_D", "dc_A"], "Elo (logistic)": ["elo_H", "elo_D", "elo_A"],
            "ML calibrated": ["ml_H", "ml_D", "ml_A"], "Final model": ["H", "D", "A"]}
    ev = played.join(mk, on="match_id")
    mask = ev[["mk_H"] + [c for v in cols.values() for c in v if c in ev]].notna().all(axis=1)
    sub, ysub = ev[mask], y[mask.to_numpy()]
    metrics = []
    for name, c in {**cols, "Bookmaker (no margin)": ["mk_H", "mk_D", "mk_A"]}.items():
        if not set(c) <= set(sub.columns) or not len(sub):
            continue
        p = sub[c].to_numpy()
        metrics.append({"model": name, "log_loss": log_loss_1x2(p, ysub), "brier": brier_1x2(p, ysub),
                        "accuracy": float(np.mean(p.argmax(1) == ysub))})
    metrics.append({"model": "Uniform 1/3", "log_loss": float(np.log(3)),
                    "brier": brier_1x2(np.full((len(ysub), 3), 1 / 3), ysub) if len(ysub) else np.nan,
                    "accuracy": np.nan})
    res["metrics"] = pd.DataFrame(metrics)
    res["n_eval"] = int(mask.sum())
    res["calibration"] = calibration_table(sub[["H", "D", "A"]].to_numpy(), ysub) if len(sub) else None

    # ---------- betting simulation, day by day, same rules as live --------------------------
    info = wide.set_index("match_id")[["date", "home", "away", "elo_diff"]].join(
        feats[["gf5_h", "gf5_a", "n_hist_home", "n_hist_away"]])
    results = played.set_index("match_id")[["hg", "ag"]]
    calibrated = bool(wide["calibrated"].any())
    bets, curve, final = _simulate(played, preds, odds, info, results, cfg, cfg["risk"], calibrated)
    res["bets"], res["curve"] = bets, curve
    res["final_bankroll"], res["start_bankroll"] = final, cfg["risk"]["bankroll"]
    res["max_drawdown"] = max_drawdown(curve["bankroll"].to_numpy())
    res["betting"] = _summary(bets)
    # Research run: same selection rules, but no stop-loss / pause, so that the strategy is
    # measured over the WHOLE period (the real run may stop early). ROI per 1 EUR flat ticket.
    relaxed = {**cfg["risk"], "stop_loss_bankroll": -1e9, "max_weekly_loss_eur": 1e9,
               "max_daily_stake_eur": 1e9}
    rb, _, _ = _simulate(played, preds, odds, info, results, cfg, relaxed, calibrated)
    if len(rb):
        rb = rb.assign(stake=1.0, profit=np.where(rb["won"], rb["odds"] - 1, -1.0))
    res["research"] = _summary(rb)
    res["baselines"] = _baselines(played, mk, results)
    return res


def _simulate(played, preds, odds, info, results, cfg, risk_cfg, calibrated):
    """Day-by-day betting with the live rules. Returns (bets, bankroll curve, final bankroll)."""
    risk = RiskManager(risk_cfg, bankroll=cfg["risk"]["bankroll"])
    bets, curve, cur_week = [], [(played["date"].min(), risk.bankroll)], None
    for day, dm in played.groupby("date"):
        wk = day.to_period("W-SUN")
        if wk != cur_week:
            risk.new_week()
            cur_week = wk
        risk.new_day()
        ids = set(dm["match_id"])
        sel = evaluate_selections(preds[preds["match_id"].isin(ids)], odds[odds["match_id"].isin(ids)],
                                  info, cfg["value"]["devig_method"], calibrated)
        tickets = pick_singles(sel, risk, cfg["value"]) + build_combos(sel, risk, cfg["value"], cfg["combos"])
        for t in tickets:
            won = all(settle(l["market"], l["selection"], *results.loc[l["match_id"]].astype(int))
                      for l in t["legs"])
            profit = risk.settle(t["stake"], t["odds"], won)
            bets.append({"date": day, "kind": t["kind"], "n_legs": len(t["legs"]), "stake": t["stake"],
                         "odds": t["odds"], "p_win": t["p_win"], "ev": t["ev"], "won": won,
                         "profit": profit, "bankroll": risk.bankroll})
        curve.append((day, risk.bankroll))
    return pd.DataFrame(bets), pd.DataFrame(curve, columns=["date", "bankroll"]), risk.bankroll


def _summary(bets: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for kind in ("single", "combo"):
        b = bets[bets["kind"] == kind] if len(bets) else bets
        if not len(b):
            summary.append({"type": kind, "tickets": 0})
            continue
        lo, hi = bootstrap_roi(b["stake"].to_numpy(), b["profit"].to_numpy())
        summary.append({"type": kind, "tickets": len(b), "staked": b["stake"].sum(),
                        "profit": b["profit"].sum(), "roi": b["profit"].sum() / b["stake"].sum(),
                        "roi_ci95_low": lo, "roi_ci95_high": hi, "hit_rate": b["won"].mean(),
                        "expected_hit_rate": b["p_win"].mean(), "mean_displayed_ev": b["ev"].mean()})
    return pd.DataFrame(summary)


def _baselines(played: pd.DataFrame, mk: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Naive strategies: they show what the bookmaker margin costs without any model."""
    df = played[["match_id", "date"]].join(
        mk[["o_H", "o_D", "o_A"]].rename(columns=lambda c: c[2:]), on="match_id").dropna()
    fav = df[["H", "D", "A"]].idxmin(axis=1)
    fav_odds = df[["H", "D", "A"]].min(axis=1)
    won = [settle("1X2", s, *results.loc[m].astype(int)) for m, s in zip(df["match_id"], fav)]
    won = np.array(won)
    flat_profit = np.where(won, fav_odds - 1, -1.0)
    combo_profit = []
    for _, g in df.assign(fav_odds=fav_odds, won=won).groupby("date"):
        g = g.nsmallest(3, "fav_odds")
        if len(g) == 3:
            combo_profit.append(g["fav_odds"].prod() - 1 if g["won"].all() else -1.0)
    combo_profit = np.array(combo_profit)
    return pd.DataFrame([
        {"strategy": "favourite flat 1 EUR", "bets": len(flat_profit),
         "roi": flat_profit.mean() if len(flat_profit) else np.nan,
         "hit_rate": won.mean() if len(won) else np.nan},
        {"strategy": "3 shortest favourites combo 1 EUR", "bets": len(combo_profit),
         "roi": combo_profit.mean() if len(combo_profit) else np.nan,
         "hit_rate": (combo_profit > 0).mean() if len(combo_profit) else np.nan},
    ])
