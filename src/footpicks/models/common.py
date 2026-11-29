"""Outils communs aux modèles : colonnes, cibles, métriques, retrait de marge, garde-fous saisons."""
from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.models.common")

PROB_COLS: list[str] = ["p_h", "p_d", "p_a", "p_o25", "p_u25", "p_btts_y", "p_btts_n"]
MARKETS: dict[str, list[str]] = {
    "1x2": ["p_h", "p_d", "p_a"],
    "ou25": ["p_o25", "p_u25"],
    "btts": ["p_btts_y", "p_btts_n"],
}
HOLDOUT_SEASONS: frozenset[str] = frozenset({"2526", "2627"})
EPS = 1e-12


def prev_season(season: str) -> str:
    """'1617' -> '1516'."""
    a, b = int(season[:2]), int(season[2:])
    return f"{(a - 1) % 100:02d}{(b - 1) % 100:02d}"


def season_key(season: str) -> int:
    """Clé de tri chronologique d'une saison codée 'AABB'."""
    return int(season[:2])


def assert_no_holdout(df: pd.DataFrame, where: str = "") -> None:
    """Assertion : aucune ligne de la saison gardée de côté (2526) ni de la saison en cours."""
    if "season" in df.columns:
        bad = set(df["season"].astype(str).unique()) & HOLDOUT_SEASONS
        assert not bad, f"Saison(s) interdite(s) {bad} présente(s) ({where})"


def filter_dev(df: pd.DataFrame) -> pd.DataFrame:
    """Retire 2526/2627 dès le chargement (développement : réglage + validation uniquement)."""
    out = df[~df["season"].astype(str).isin(HOLDOUT_SEASONS)].copy()
    assert_no_holdout(out, "filter_dev")
    return out


def assert_known_before(used: pd.DataFrame, pred: pd.DataFrame, where: str) -> None:
    """Horloge v1.1 : tout match d'entraînement / calibration est terminé avant le 1er relevé prédit."""
    if "result_time" in used.columns and "info_cutoff" in pred.columns and len(used) and len(pred):
        last, first = pd.to_datetime(used["result_time"]).max(), pd.to_datetime(pred["info_cutoff"]).min()
        assert last < first, f"{where} : résultat connu à {last} >= cutoff {first}"


def outcome_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Cibles : y_1x2 (0=H,1=D,2=A), y_o25 (1 si > 2,5 buts), y_btts (1 si les deux marquent)."""
    hg = df["fthg"].to_numpy(dtype=float)
    ag = df["ftag"].to_numpy(dtype=float)
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(float)
    ok = ~(np.isnan(hg) | np.isnan(ag))
    out = pd.DataFrame(index=df.index)
    out["y_1x2"] = np.where(ok, y, np.nan)
    out["y_o25"] = np.where(ok, (hg + ag > 2.5).astype(float), np.nan)
    out["y_btts"] = np.where(ok, ((hg > 0) & (ag > 0)).astype(float), np.nan)
    return out


def devig(odds: Sequence[np.ndarray] | np.ndarray, method: str = "proportional") -> np.ndarray:
    """Probabilités sans marge à partir de cotes décimales (n, k). NaN si une cote manque.

    Utilise footpicks.markets.devig si disponible, sinon méthode proportionnelle locale.
    """
    arr = np.column_stack([np.asarray(o, dtype=float) for o in odds]) if isinstance(odds, (list, tuple)) else np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / arr
        inv[~np.isfinite(inv) | (arr <= 1.0)] = np.nan
        if method == "power":
            out = np.full_like(inv, np.nan)
            for i, row in enumerate(inv):
                if np.isnan(row).any():
                    continue
                lo, hi = 0.5, 2.0
                for _ in range(60):
                    k = 0.5 * (lo + hi)
                    s = np.sum(row ** k)
                    lo, hi = (k, hi) if s > 1 else (lo, k)
                out[i] = row ** k / np.sum(row ** k)
            return out
        return inv / inv.sum(axis=1, keepdims=True)


def market_probs(df: pd.DataFrame, closing: bool = False, fallback_avg: bool = False) -> pd.DataFrame:
    """Probas Pinnacle sans marge (ouverture par défaut, clôture si closing) : p_h p_d p_a p_o25 p_u25.

    fallback_avg : ligne par ligne, si la cote Pinnacle manque (1X2 : ps_* ; O/U : p_o25/p_u25,
    absentes avant 1920), utilise la moyenne du marché (avg_* ; avgc_* en clôture) sans marge, et
    met `src_avg_1x2` / `src_avg_ou` à 1. Même règle que les features mkt_ (footpicks.features.market).
    Pour les ENTRÉES de modèle uniquement ; l'évaluation « Pinnacle » se fait sans ce repli.
    """
    if closing:
        c1, cou = ["psc_h", "psc_d", "psc_a"], ["pc_o25", "pc_u25"]
    else:
        c1, cou = ["ps_h", "ps_d", "ps_a"], ["p_o25", "p_u25"]
    out = pd.DataFrame(index=df.index)
    if all(c in df.columns for c in c1):
        p = devig(df[c1].to_numpy(dtype=float))
        out["p_h"], out["p_d"], out["p_a"] = p[:, 0], p[:, 1], p[:, 2]
    else:
        out["p_h"] = out["p_d"] = out["p_a"] = np.nan
    if all(c in df.columns for c in cou):
        p = devig(df[cou].to_numpy(dtype=float))
        out["p_o25"], out["p_u25"] = p[:, 0], p[:, 1]
    else:
        out["p_o25"] = out["p_u25"] = np.nan
    if fallback_avg:
        pre = "avgc_" if closing else "avg_"
        for keys, flag in ((["p_h", "p_d", "p_a"], "src_avg_1x2"), (["p_o25", "p_u25"], "src_avg_ou")):
            fb = [pre + k[2:] for k in keys]
            miss = out[keys[0]].isna().to_numpy()
            out[flag] = 0.0
            if miss.any() and all(c in df.columns for c in fb):
                p = devig(df.loc[miss, fb].to_numpy(dtype=float))
                out.loc[miss, keys] = p
                out.loc[miss, flag] = np.where(np.isnan(p[:, 0]), 0.0, 1.0)
    out["p_btts_y"] = out["p_btts_n"] = np.nan
    return out


def logloss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log loss par ligne. p : (n, k) probas ; y : (n,) indices de classe."""
    yi = y.astype(int)
    return -np.log(np.clip(p[np.arange(len(yi)), yi], EPS, 1.0))


def brier_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Brier multiclasse par ligne (somme sur les classes)."""
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y.astype(int)] = 1.0
    return np.sum((p - onehot) ** 2, axis=1)


def market_arrays(probs: pd.DataFrame, targets: pd.DataFrame, market: str, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
    """(p, y) pour un marché, en ne gardant que les lignes complètes."""
    cols = [prefix + c for c in MARKETS[market]]
    tcol = {"1x2": "y_1x2", "ou25": "y_o25", "btts": "y_btts"}[market]
    p = probs.reindex(targets.index)[cols].to_numpy(dtype=float)
    y = targets[tcol].to_numpy(dtype=float)
    if market != "1x2":
        y = 1.0 - y  # colonne 0 = oui/plus, donc classe 0 si l'événement se produit
    ok = ~(np.isnan(p).any(axis=1) | np.isnan(y))
    return p[ok], y[ok]


def evaluate(probs: pd.DataFrame, targets: pd.DataFrame, prefix: str = "", markets: Iterable[str] = MARKETS) -> dict[str, dict[str, float]]:
    """Log loss et Brier moyens par marché."""
    res: dict[str, dict[str, float]] = {}
    for m in markets:
        p, y = market_arrays(probs, targets, m, prefix)
        if len(y) == 0:
            continue
        res[m] = {"logloss": float(logloss_rows(p, y).mean()), "brier": float(brier_rows(p, y).mean()), "n": int(len(y))}
    return res


def to_logits_multi(p: np.ndarray) -> np.ndarray:
    """(n,3) -> (n,2) : log(p_h/p_d), log(p_a/p_d)."""
    q = np.clip(p, 1e-6, 1.0)
    return np.column_stack([np.log(q[:, 0] / q[:, 1]), np.log(q[:, 2] / q[:, 1])])


def to_logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def matchday_groups(df: pd.DataFrame) -> np.ndarray:
    """Groupes « journée » pour le bootstrap : championnat × semaine (lundi) du match."""
    d = pd.to_datetime(df["date"])
    wk = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    return (df["league"].astype(str) + "_" + wk).to_numpy()


def bootstrap_diff_se(loss_a: np.ndarray, loss_b: np.ndarray, groups: np.ndarray, n_boot: int = 500, seed: int = 0) -> float:
    """Erreur standard de mean(loss_a - loss_b) par bootstrap de blocs (journées)."""
    d = loss_a - loss_b
    codes, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(codes))
    cnts = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(means.std(ddof=1))
