"""Métriques : qualité des probabilités (log loss, Brier, calibration) et des paris (ROI, IC
bootstrap par journée, CLV, séries, drawdown), p-valeurs et correction de Holm."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from footpicks.markets import devig
from footpicks.models.common import MARKETS, brier_rows, logloss_rows, market_probs, outcome_targets

log = logging.getLogger("footpicks.backtest.metrics")

# --------------------------------------------------------------------------- dévigoration de MESURE (CLV, filtre, go/no-go)
# Objections 15-16 de l'auditeur (phase 3) : la méthode proportionnelle surestime la proba des
# outsiders, donc sous-estime leur cote équitable de clôture et gonfle la CLV des cotes longues
# (Bet365 > 6 : fréquence observée 9,63 %, proportionnelle 10,62 %, power 9,97 %). Toute MESURE
# (CLV, proba équitable de clôture, consensus du filtre CLV, référence go/no-go) utilise donc
# « power » par défaut (config ``metrics.devig_method``). C'est une correction de mesure, pas un
# réglage : aucune règle ni aucun seuil n'est modifié. La proportionnelle reste calculée en sensibilité.
DEFAULT_DEVIG = "power"
SENSITIVITY_DEVIG = "proportional"


def devig_method(config: dict[str, Any] | None = None) -> str:
    """Méthode de dévigoration des MESURES : ``config.metrics.devig_method`` (défaut « power »)."""
    m = ((config or {}).get("metrics") or {}).get("devig_method", DEFAULT_DEVIG)
    if m not in ("proportional", "power", "shin"):
        raise ValueError(f"metrics.devig_method inconnue : {m!r}")
    return m


def fair_probs(odds: Any, method: str | None = None) -> np.ndarray:
    """Probas équitables (sans marge) d'un marché complet, méthode de mesure (défaut « power »).
    ``odds`` : liste des cotes d'un marché (H, D, A ou Over, Under) ou tableau (n, k)."""
    return devig(np.asarray(odds, dtype=float), method=method or DEFAULT_DEVIG)


def clv_log(taken_odds: Any, fair_close_odds: Any) -> np.ndarray | float:
    """CLV = log(cote prise / cote équitable de clôture)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.asarray(taken_odds, dtype=float) / np.asarray(fair_close_odds, dtype=float))
    return float(out) if np.ndim(out) == 0 else out


def clv_from_close(taken_odds: float, close_market_odds: Any, idx: int, method: str | None = None) -> float:
    """CLV d'UNE sélection : ``close_market_odds`` = cotes de clôture du marché complet (référence,
    ex. Pinnacle H/D/A), ``idx`` = position de la sélection. Méthode « power » par défaut.
    C'est la fonction à utiliser en direct (``picks/settle``, go/no-go) comme dans le backtest."""
    p = fair_probs(close_market_odds, method)
    if p.ndim != 1 or not np.isfinite(p[idx]) or p[idx] <= 0:
        return float("nan")
    return float(np.log(float(taken_odds) * p[idx]))

N_BOOT = 10_000
MODEL_LABELS = {"blend_": "Mélange", "dc_": "Dixon-Coles", "gbm_": "GBM", "pin_open_": "Pinnacle ouverture", "pin_close_": "Pinnacle clôture"}


# --------------------------------------------------------------------------- probabilités
def prob_table(matches: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    """Probas de toutes les sources pour les matchs de ``probs`` : modèles + Pinnacle ouverture/clôture."""
    m = matches.set_index("match_id").reindex(probs.index)
    po = market_probs(m, closing=False).add_prefix("pin_open_")
    pc = market_probs(m, closing=True).add_prefix("pin_close_")
    return pd.concat([probs, po, pc], axis=1)


def prob_metrics(matches: pd.DataFrame, probs: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    """Log loss / Brier par marché et source, sur l'échantillon COMMUN aux sources disponibles
    pour ce marché (Pinnacle n'a pas de BTTS). Ajoute aussi les modèles sur tous les matchs."""
    tab = prob_table(matches, probs)
    m = matches.set_index("match_id").reindex(probs.index)
    tg = outcome_targets(m)
    rows = []
    for market, cols in MARKETS.items():
        srcs = list(prefixes) + ([] if market == "btts" else ["pin_open_", "pin_close_"])
        tcol = {"1x2": "y_1x2", "ou25": "y_o25", "btts": "y_btts"}[market]
        y = tg[tcol].to_numpy(float)
        if market != "1x2":
            y = 1.0 - y
        okall = ~np.isnan(y)
        for s in srcs:
            okall &= ~np.isnan(tab[[s + c for c in cols]].to_numpy(float)).any(axis=1)
        for s in srcs:
            p = tab[[s + c for c in cols]].to_numpy(float)
            rows.append({"market": market, "source": MODEL_LABELS.get(s, s), "sample": "commun", "n": int(okall.sum()),
                         "logloss": float(logloss_rows(p[okall], y[okall]).mean()) if okall.any() else np.nan,
                         "brier": float(brier_rows(p[okall], y[okall]).mean()) if okall.any() else np.nan})
        for s in prefixes:
            p = tab[[s + c for c in cols]].to_numpy(float)
            ok = ~np.isnan(y) & ~np.isnan(p).any(axis=1)
            if ok.sum() != okall.sum():
                rows.append({"market": market, "source": MODEL_LABELS.get(s, s), "sample": "tous", "n": int(ok.sum()),
                             "logloss": float(logloss_rows(p[ok], y[ok]).mean()), "brier": float(brier_rows(p[ok], y[ok]).mean())})
    return pd.DataFrame(rows)


def calibration(matches: pd.DataFrame, probs: pd.DataFrame, sources: tuple[str, ...], n_bins: int = 10) -> dict[str, pd.DataFrame]:
    """Courbes de calibration par déciles de proba prévue (1X2 : 3 issues empilées ; O/U : p_o25)."""
    tab = prob_table(matches, probs)
    m = matches.set_index("match_id").reindex(probs.index)
    tg = outcome_targets(m)
    out: dict[str, pd.DataFrame] = {}
    for market in ("1x2", "ou25"):
        rows = []
        for s in sources:
            if market == "1x2":
                p = tab[[s + c for c in MARKETS["1x2"]]].to_numpy(float)
                y = np.column_stack([tg["y_1x2"] == k for k in range(3)]).astype(float)
                y[tg["y_1x2"].isna().to_numpy()] = np.nan
                p, y = p.ravel(), y.ravel()
            else:
                p = tab[s + "p_o25"].to_numpy(float)
                y = tg["y_o25"].to_numpy(float)
            ok = ~np.isnan(p) & ~np.isnan(y)
            p, y = p[ok], y[ok]
            if len(p) < n_bins:
                continue
            q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
            b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, n_bins - 1)
            for k in range(n_bins):
                sel = b == k
                if sel.any():
                    rows.append({"source": MODEL_LABELS.get(s, s), "bin": k, "p_mean": p[sel].mean(), "freq": y[sel].mean(), "n": int(sel.sum())})
        out[market] = pd.DataFrame(rows)
    return out


# --------------------------------------------------------------------------- paris
def bootstrap_roi(bets: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float, np.ndarray]:
    """Bootstrap par journée (date) du ROI = Σ gains / Σ mises. Renvoie (IC bas, IC haut,
    p-valeur unilatérale de ROI > 0, tirages). p = (1 + #{ROI* ≤ 0}) / (B + 1)."""
    if bets.empty or bets["stake"].sum() <= 0:
        return np.nan, np.nan, 1.0, np.array([])
    g = bets.groupby("date").agg(profit=("profit", "sum"), stake=("stake", "sum"))
    P, S = g["profit"].to_numpy(), g["stake"].to_numpy()
    rng = np.random.default_rng(seed)
    D = len(g)
    rois = np.empty(n_boot)
    chunk = max(1, 2_000_000 // max(D, 1))
    for i in range(0, n_boot, chunk):
        j = min(n_boot, i + chunk)
        idx = rng.integers(0, D, size=(j - i, D))
        rois[i:j] = P[idx].sum(axis=1) / S[idx].sum(axis=1)
    lo, hi = np.percentile(rois, [2.5, 97.5])
    p = (1 + np.sum(rois <= 0)) / (n_boot + 1)
    # Plancher « test du signe » (recalcul v2 après audit) : avec D journées/relevés, le bootstrap
    # percentile ne voit jamais de ROI ≤ 0 si toutes sont gagnantes (p = 1/(B+1) avec UN seul pari
    # gagnant). Sous l'hypothèse nulle symétrique, P(D journées toutes positives) = 0,5^D : la p-valeur
    # ne peut pas être plus petite. Négligeable dès D ≥ 14 (< 1e-4) ; v1 non concernée.
    p = max(p, 0.5 ** D)
    return float(lo), float(hi), float(p), rois


def losing_streaks(bets: pd.DataFrame) -> dict[str, float]:
    """Pire série de pertes consécutives (en nombre, et sa perte en €) et série la plus coûteuse en €."""
    longest, longest_eur, worst_eur, cur_n, cur_eur = 0, 0.0, 0.0, 0, 0.0
    for won, profit in zip(bets["won"], bets["profit"]):
        if won:
            cur_n, cur_eur = 0, 0.0
            continue
        cur_n += 1
        cur_eur += -profit
        if cur_n > longest or (cur_n == longest and cur_eur > longest_eur):
            longest, longest_eur = cur_n, cur_eur
        worst_eur = max(worst_eur, cur_eur)
    return {"streak_n": longest, "streak_n_eur": longest_eur, "streak_max_eur": worst_eur}


def drawdown(equity: pd.Series, initial: float) -> tuple[float, float]:
    """Drawdown max (en € et en % du pic) d'une courbe de bankroll, pic initial = bankroll de départ."""
    if equity.empty:
        return 0.0, 0.0
    e = np.concatenate([[initial], equity.to_numpy(float)])
    peak = np.maximum.accumulate(e)
    dd = peak - e
    i = int(np.argmax(dd))
    return float(dd[i]), float(dd[i] / peak[i]) if peak[i] > 0 else 0.0


def bet_metrics(bets: pd.DataFrame, equity: pd.DataFrame, initial: float, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Métriques de paris d'une variante (simulation complète ou à plat)."""
    n = int(len(bets))
    res: dict[str, Any] = {"n": n}
    if n == 0:
        res.update({"staked": 0.0, "profit": 0.0, "roi": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": 1.0, "hit": np.nan,
                    "mean_odds": np.nan, "months_pos": np.nan, "n_months": 0, "streak_n": 0, "streak_n_eur": 0.0, "streak_max_eur": 0.0,
                    "dd_eur": 0.0, "dd_pct": 0.0, "clv_mean": np.nan, "clv_pos": np.nan, "clv_prop_mean": np.nan, "clv_fallback": 0, "final_bankroll": initial,
                    "n_days": 0, "n_simple": 0, "n_combine": 0})
        return res
    b = bets.sort_values(["date"], kind="stable")
    staked, profit = float(b["stake"].sum()), float(b["profit"].sum())
    lo, hi, p, _ = bootstrap_roi(b, n_boot, seed)
    month = b["date"].astype(str).str[:7]
    mp = b.groupby(month)["profit"].sum()
    dd_eur, dd_pct = drawdown(equity["bankroll"], initial) if not equity.empty else (0.0, 0.0)
    clv = b["clv"].astype(float)
    res.update(
        {
            "staked": staked,
            "profit": profit,
            "roi": profit / staked,
            "ci_lo": lo,
            "ci_hi": hi,
            "p_value": p,
            "hit": float(b["won"].astype(bool).mean()),
            "mean_odds": float(b["odds"].mean()),
            "months_pos": float((mp > 0).mean()),
            "n_months": int(len(mp)),
            "dd_eur": dd_eur,
            "dd_pct": dd_pct,
            "clv_mean": float(clv.mean()),
            "clv_pos": float((clv > 0).mean()),
            # sensibilité (objection 15) : même paris, CLV avec la clôture dévigorée « proportionnelle »
            "clv_prop_mean": float(b["clv_prop"].astype(float).mean()) if "clv_prop" in b.columns else np.nan,
            "clv_fallback": int(b["clv_fallback"].astype(bool).sum()),
            "final_bankroll": float(equity["bankroll"].iloc[-1]) if not equity.empty else initial,
            "n_days": int(b["date"].nunique()),
            "n_simple": int((b["kind"] == "simple").sum()),
            "n_combine": int((b["kind"] == "combine").sum()),
        }
    )
    res.update(losing_streaks(b))
    return res


def breakdown(bets: pd.DataFrame, by: str) -> pd.DataFrame:
    """Ventilation (championnat / marché / type) : n, mises, gains, ROI, réussite, cote moyenne, CLV."""
    if bets.empty:
        return pd.DataFrame(columns=[by, "n", "staked", "profit", "roi", "hit", "mean_odds", "clv_mean"])
    g = bets.groupby(by)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "staked": g["stake"].sum(),
            "profit": g["profit"].sum(),
            "hit": g["won"].mean(),
            "mean_odds": g["odds"].mean(),
            "clv_mean": g["clv"].mean(),
        }
    )
    out["roi"] = out["profit"] / out["staked"]
    return out.reset_index()


def monthly(bets: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["month", "profit", "staked"])
    m = bets.assign(month=bets["date"].astype(str).str[:7]).groupby("month").agg(profit=("profit", "sum"), staked=("stake", "sum"))
    return m.reset_index()


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Correction de Holm-Bonferroni (p ajustées, monotones)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
