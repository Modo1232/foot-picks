"""Groupe ``lg_`` : tendances du championnat sur une fenêtre glissante passée.

Fenêtre : matchs du même championnat dont le résultat est connu dans les ``LEAGUE_WINDOW_DAYS`` jours
précédant l'instant de la requête c (intervalle [c - 365 j, c[ sur ``avail``) ; c = relevé des cotes
du match en mode ``snapshot``, date du match en mode ``date``. Moins de ``MIN_MATCHES`` matchs -> NaN.
Fournit aussi (non exportées) les moyennes utilisées comme a priori par ``ha_`` et ``promo_``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("footpicks.features.league")

LEAGUE_WINDOW_DAYS = 365
MIN_MATCHES = 20

COLUMNS = ["lg_goals_mean", "lg_draw_rate", "lg_home_win_rate", "lg_home_adv", "lg_o25_rate",
           "lg_btts_rate", "lg_xg_mean"]


def league_means(df: pd.DataFrame, window_days: int = LEAGUE_WINDOW_DAYS) -> pd.DataFrame:
    """Moyennes de championnat strictement passées, alignées sur df. Colonnes internes ``_lg_*`` incluses."""
    hg, ag = df["fthg"], df["ftag"]
    ok = (hg.notna() & ag.notna()).astype(float)
    xok = (df["home_xg"].notna() & df["away_xg"].notna()).astype(float)
    ev = pd.DataFrame({
        "league": df["league"], "dt": df["avail"], "n": ok,
        "hg": hg.fillna(0.0) * ok, "ag": ag.fillna(0.0) * ok,
        "draw": ((hg == ag) & (ok > 0)).astype(float), "hwin": ((hg > ag) & (ok > 0)).astype(float),
        "o25": ((hg + ag) > 2.5).astype(float) * ok, "btts": ((hg > 0) & (ag > 0)).astype(float) * ok,
        "nx": xok, "hxg": df["home_xg"].fillna(0.0) * xok, "axg": df["away_xg"].fillna(0.0) * xok,
    })
    vals = ["n", "hg", "ag", "draw", "hwin", "o25", "btts", "nx", "hxg", "axg"]
    out = pd.DataFrame(index=df.index, columns=[f"_s_{v}" for v in vals], dtype=float)
    for league, idx in df.groupby("league").groups.items():
        e = ev.loc[idx].groupby("dt")[vals].sum().sort_index()
        dates = e.index.to_numpy()
        cum = np.vstack([np.zeros(len(vals)), np.cumsum(e.to_numpy(), axis=0)])  # cum[i] = somme dates[:i]
        qd = df.loc[idx, "cut"].to_numpy()
        hi = np.searchsorted(dates, qd, side="left")  # résultats connus < c
        lo = np.searchsorted(dates, qd - np.timedelta64(window_days, "D"), side="left")  # connus < c - w
        out.loc[idx, :] = cum[hi] - cum[lo]
    n = out["_s_n"].to_numpy(dtype=float)
    nx = out["_s_nx"].to_numpy(dtype=float)
    valid = n >= MIN_MATCHES
    xvalid = nx >= MIN_MATCHES

    def m(col: str, ok: np.ndarray = valid, den: np.ndarray = n) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ok, out[col].to_numpy(dtype=float) / den, np.nan)

    res = pd.DataFrame(index=df.index)
    res["_lg_hg"] = m("_s_hg")
    res["_lg_ag"] = m("_s_ag")
    res["_lg_hxg"] = m("_s_hxg", xvalid, nx)
    res["_lg_axg"] = m("_s_axg", xvalid, nx)
    res["lg_goals_mean"] = res["_lg_hg"] + res["_lg_ag"]
    res["lg_draw_rate"] = m("_s_draw")
    res["lg_home_win_rate"] = m("_s_hwin")
    res["lg_home_adv"] = res["_lg_hg"] - res["_lg_ag"]
    res["lg_o25_rate"] = m("_s_o25")
    res["lg_btts_rate"] = m("_s_btts")
    res["lg_xg_mean"] = res["_lg_hxg"] + res["_lg_axg"]
    return res


def compute(df: pd.DataFrame, lgm: pd.DataFrame) -> pd.DataFrame:
    """Colonnes publiques ``lg_`` à partir de ``league_means``."""
    return lgm[COLUMNS].copy()
