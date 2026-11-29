"""Groupes ``mkt_`` (défaut) et ``mktmove_`` (scénario de relevé tardif UNIQUEMENT).

``mkt_`` : probabilités sans marge (méthode proportionnelle, cf. contrat) des cotes Pinnacle
d'OUVERTURE du match lui-même (ps_h/ps_d/ps_a, p_o25/p_u25) et marges implicites. Si Pinnacle
manque, repli sur la moyenne du marché à l'ouverture (avg_*) et ``mkt_fallback_avg`` = 1.

``mktmove_`` : mouvement ouverture -> clôture (proba clôture - proba ouverture). La clôture n'est
connue qu'au coup d'envoi : ce groupe n'est JAMAIS inclus par défaut dans ``build_features`` et ne
doit servir que pour un scénario où l'on relève les cotes juste avant le match.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from footpicks.markets import devig, implied_margin

log = logging.getLogger("footpicks.features.market")

COLUMNS = ["mkt_p_h", "mkt_p_d", "mkt_p_a", "mkt_p_o25", "mkt_margin_1x2", "mkt_margin_ou",
           "mkt_fallback_avg"]
MOVE_COLUMNS = ["mktmove_d_h", "mktmove_d_d", "mktmove_d_a", "mktmove_d_o25"]


def _open_1x2(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ps = df[["ps_h", "ps_d", "ps_a"]].to_numpy(dtype=float)
    avg = df[["avg_h", "avg_d", "avg_a"]].to_numpy(dtype=float)
    ps_ok = ~np.isnan(devig(ps)).any(axis=1)
    return np.where(ps_ok[:, None], ps, avg), ~ps_ok


def _open_ou(df: pd.DataFrame) -> np.ndarray:
    ps = df[["p_o25", "p_u25"]].to_numpy(dtype=float)
    avg = df[["avg_o25", "avg_u25"]].to_numpy(dtype=float)
    ok = ~np.isnan(devig(ps)).any(axis=1)
    return np.where(ok[:, None], ps, avg)


def compute(df: pd.DataFrame) -> pd.DataFrame:
    o1, fb = _open_1x2(df)
    ou = _open_ou(df)
    p = devig(o1)
    pou = devig(ou)
    out = pd.DataFrame(index=df.index)
    out["mkt_p_h"], out["mkt_p_d"], out["mkt_p_a"] = p[:, 0], p[:, 1], p[:, 2]
    out["mkt_p_o25"] = pou[:, 0]
    out["mkt_margin_1x2"] = implied_margin(o1)
    out["mkt_margin_ou"] = implied_margin(ou)
    out["mkt_fallback_avg"] = np.where(np.isnan(p[:, 0]), np.nan, fb.astype(float))
    return out[COLUMNS]


def compute_move(df: pd.DataFrame) -> pd.DataFrame:
    """Mouvement ouverture -> clôture (Pinnacle). RELEVÉ TARDIF UNIQUEMENT (utilise la clôture)."""
    po = devig(df[["ps_h", "ps_d", "ps_a"]].to_numpy(dtype=float))
    pc = devig(df[["psc_h", "psc_d", "psc_a"]].to_numpy(dtype=float))
    qo = devig(df[["p_o25", "p_u25"]].to_numpy(dtype=float))
    qc = devig(df[["pc_o25", "pc_u25"]].to_numpy(dtype=float))
    out = pd.DataFrame(index=df.index)
    out["mktmove_d_h"], out["mktmove_d_d"], out["mktmove_d_a"] = (pc - po).T
    out["mktmove_d_o25"] = (qc - qo)[:, 0]
    return out[MOVE_COLUMNS]
