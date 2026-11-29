"""Utilitaires de marché : marge implicite, probabilités sans marge (devig), double chance.

Toutes les fonctions sont vectorisées : on accepte
- une liste de cotes d'un seul match, ex. ``[2.10, 3.40, 3.60]`` -> tableau (k,) ;
- un tableau / DataFrame (n, k) (une ligne par match) -> tableau (n, k) ;
- une liste / un tuple de colonnes, ex. ``(df.ps_h, df.ps_d, df.ps_a)`` -> tableau (n, k).

Une ligne contenant une cote manquante, infinie ou <= 1 donne NaN partout.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.markets")

Method = Literal["proportional", "power", "shin"]
_N_ITER = 80  # itérations de bissection (précision ~1e-20 sur l'intervalle de recherche)


def _as_2d(odds: Sequence | np.ndarray | pd.DataFrame) -> tuple[np.ndarray, bool]:
    """Convertit l'entrée en tableau (n, k). Renvoie aussi un drapeau « entrée 1D »."""
    if isinstance(odds, pd.DataFrame):
        return odds.to_numpy(dtype=float), False
    if isinstance(odds, (list, tuple)) and len(odds) > 0 and np.ndim(odds[0]) >= 1:
        return np.column_stack([np.asarray(o, dtype=float) for o in odds]), False
    arr = np.asarray(odds, dtype=float)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim != 2:
        raise ValueError(f"cotes de dimension {arr.ndim} non supportée")
    return arr, False


def _implied(arr: np.ndarray) -> np.ndarray:
    """1/cote, avec NaN sur toute la ligne si une cote est invalide."""
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 1.0 / arr
    bad = ~np.isfinite(arr) | (arr <= 1.0)
    q[bad.any(axis=1)] = np.nan
    return q


def implied_margin(odds: Sequence | np.ndarray | pd.DataFrame) -> np.ndarray | float:
    """Marge (overround) du bookmaker : somme(1/cote) - 1."""
    arr, one = _as_2d(odds)
    m = np.sum(_implied(arr), axis=1) - 1.0
    return float(m[0]) if one else m


def _power(q: np.ndarray) -> np.ndarray:
    """Méthode « power » : p_i = q_i^c avec c tel que somme(p) = 1 (bissection vectorisée)."""
    ok = ~np.isnan(q).any(axis=1)
    lo = np.full(q.shape[0], 0.05)
    hi = np.full(q.shape[0], 20.0)
    qq = np.where(ok[:, None], q, 0.5)
    for _ in range(_N_ITER):
        c = 0.5 * (lo + hi)
        s = np.sum(qq ** c[:, None], axis=1)
        # somme décroissante en c (q < 1) : s > 1 -> il faut un c plus grand
        lo = np.where(s > 1.0, c, lo)
        hi = np.where(s > 1.0, hi, c)
    c = 0.5 * (lo + hi)
    p = qq ** c[:, None]
    p = p / p.sum(axis=1, keepdims=True)
    p[~ok] = np.nan
    return p


def _shin(q: np.ndarray) -> np.ndarray:
    """Méthode de Shin (1993) : proportion z de parieurs initiés, résolue par bissection.

    p_i(z) = (sqrt(z^2 + 4 (1-z) q_i^2 / Q) - z) / (2 (1-z)), Q = somme(q) ; on cherche somme(p) = 1.
    Si Q <= 1 (pas de marge), on revient à la normalisation proportionnelle.
    """
    ok = ~np.isnan(q).any(axis=1)
    qq = np.where(ok[:, None], q, 0.5)
    Q = qq.sum(axis=1, keepdims=True)

    def probs(z: np.ndarray) -> np.ndarray:
        z = z[:, None]
        return (np.sqrt(z**2 + 4.0 * (1.0 - z) * qq**2 / Q) - z) / (2.0 * (1.0 - z))

    lo = np.zeros(q.shape[0])
    hi = np.full(q.shape[0], 0.5)
    for _ in range(_N_ITER):
        z = 0.5 * (lo + hi)
        s = probs(z).sum(axis=1)
        lo = np.where(s > 1.0, z, lo)
        hi = np.where(s > 1.0, hi, z)
    p = probs(0.5 * (lo + hi))
    p = p / p.sum(axis=1, keepdims=True)  # corrige l'erreur résiduelle de bissection
    no_margin = (Q[:, 0] <= 1.0)
    p[no_margin] = qq[no_margin] / Q[no_margin]
    p[~ok] = np.nan
    return p


def devig(odds: Sequence | np.ndarray | pd.DataFrame, method: Method = "proportional") -> np.ndarray:
    """Probabilités sans marge à partir de cotes décimales.

    method :
      - ``"proportional"`` (défaut, cf. contrat) : p_i = (1/o_i) / somme(1/o) ;
      - ``"power"`` : p_i = (1/o_i)^c, retire plus de marge sur les outsiders (biais favori-outsider) ;
      - ``"shin"`` : modèle de Shin (initiés), effet similaire à « power ».
    """
    arr, one = _as_2d(odds)
    q = _implied(arr)
    if method == "proportional":
        p = q / q.sum(axis=1, keepdims=True)
    elif method == "power":
        p = _power(q)
    elif method == "shin":
        p = _shin(q)
    else:
        raise ValueError(f"méthode de devig inconnue : {method!r}")
    return p[0] if one else p


def double_chance_probs(p_1x2: Sequence | np.ndarray | pd.DataFrame) -> np.ndarray:
    """Probas 1X2 (n, 3) -> probas double chance (n, 3) dans l'ordre (1X, X2, 12)."""
    p, one = _as_2d(p_1x2)
    if p.shape[1] != 3:
        raise ValueError("p_1x2 doit avoir 3 colonnes (H, D, A)")
    out = np.column_stack([p[:, 0] + p[:, 1], p[:, 1] + p[:, 2], p[:, 0] + p[:, 2]])
    return out[0] if one else out


def fair_odds(probs: np.ndarray | float, margin: float = 0.0) -> np.ndarray | float:
    """Cote = 1 / (p × (1 + marge)). marge = 0 -> cote équitable."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / (np.asarray(probs, dtype=float) * (1.0 + margin))


def double_chance_odds(
    odds_1x2: Sequence | np.ndarray | pd.DataFrame,
    margin: float = 0.0,
    method: Method = "proportional",
) -> np.ndarray:
    """Cotes double chance (1X, X2, 12) dérivées des cotes 1X2 : devig puis 1/(p (1+marge))."""
    p = devig(odds_1x2, method=method)
    return fair_odds(double_chance_probs(p), margin)
