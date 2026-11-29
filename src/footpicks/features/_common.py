"""Briques communes aux groupes de features (préparation, table équipe-match, fenêtres « as-of »).

Principe anti-fuite central : toutes les statistiques d'un match sont lues via ``asof_window``, qui
ne renvoie que l'état agrégé des événements d'instant STRICTEMENT antérieur à l'instant de la requête
(``merge_asof(..., allow_exact_matches=False)``). Deux horloges (``prepare(..., mode=)``) :

* ``"snapshot"`` (défaut, v1.1) : événement = ``result_time`` (coup d'envoi + 2 h ; lendemain 00:00
  avant 1920), requête = ``info_cutoff`` (relevé des cotes d'ouverture, cf. ``footpicks.clock``).
  Un match du dimanche ne voit donc pas les résultats du samedi.
* ``"date"`` (v1) : événement et requête = date du match (dates strictement antérieures).
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from footpicks.clock import info_cutoff, result_time

log = logging.getLogger("footpicks.features.common")

REQUIRED = ["match_id", "league", "season", "date", "home_team", "away_team"]
NUMERIC_OPTIONAL = [
    "fthg", "ftag", "home_xg", "away_xg",
    "ps_h", "ps_d", "ps_a", "psc_h", "psc_d", "psc_a",
    "avg_h", "avg_d", "avg_a", "p_o25", "p_u25", "pc_o25", "pc_u25", "avg_o25", "avg_u25",
]


def n_teams_for(league: str, season: str) -> int:
    """Nombre de clubs (statique, connu avant la saison ; ne dépend pas des données)."""
    if league == "BUN":
        return 18
    if league == "L1" and season >= "2324":
        return 18
    return 20


def prev_season_code(season: str) -> str:
    """``"1617"`` -> ``"1516"``."""
    a, b = int(season[:2]), int(season[2:])
    return f"{(a - 1) % 100:02d}{(b - 1) % 100:02d}"


MODES = ("snapshot", "date")


def prepare(matches: pd.DataFrame, mode: str = "snapshot") -> pd.DataFrame:
    """Copie normalisée : index 0..n-1, colonnes ``dt`` (datetime du jour), ``avail`` (résultat connu),
    ``cut`` (instant de la requête) et colonnes numériques présentes."""
    if mode not in MODES:
        raise ValueError(f"mode inconnu : {mode!r} (attendu : {MODES})")
    missing = [c for c in REQUIRED if c not in matches.columns]
    if missing:
        raise ValueError(f"colonnes manquantes dans matches : {missing}")
    if matches["match_id"].duplicated().any():
        raise ValueError("match_id dupliqués dans matches")
    df = matches.reset_index(drop=True).copy()
    df["season"] = df["season"].astype(str)
    df["dt"] = pd.to_datetime(df["date"].astype(str).str[:10]).astype("datetime64[ns]")
    if mode == "snapshot":
        df["avail"] = result_time(df).to_numpy()
        df["cut"] = info_cutoff(df).to_numpy()
        assert (df["avail"] > df["cut"]).all(), "un match serait connu avant son propre relevé"
    else:
        df["avail"] = df["dt"]
        df["cut"] = df["dt"]
    for c in NUMERIC_OPTIONAL:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float) if c in df.columns else np.nan
    return df


def team_long(df: pd.DataFrame) -> pd.DataFrame:
    """Deux lignes par match (point de vue de chaque équipe). ``row`` = position du match dans df."""
    base = {"row": np.arange(len(df)), "league": df["league"].to_numpy(), "season": df["season"].to_numpy(),
            "dt": df["dt"].to_numpy(), "avail": df["avail"].to_numpy()}
    home = pd.DataFrame({**base, "team": df["home_team"].to_numpy(), "opp": df["away_team"].to_numpy(),
                         "is_home": True, "gf": df["fthg"].to_numpy(), "ga": df["ftag"].to_numpy(),
                         "xgf": df["home_xg"].to_numpy(), "xga": df["away_xg"].to_numpy()})
    away = pd.DataFrame({**base, "team": df["away_team"].to_numpy(), "opp": df["home_team"].to_numpy(),
                         "is_home": False, "gf": df["ftag"].to_numpy(), "ga": df["fthg"].to_numpy(),
                         "xgf": df["away_xg"].to_numpy(), "xga": df["home_xg"].to_numpy()})
    tm = pd.concat([home, away], ignore_index=True)
    played = tm["gf"].notna() & tm["ga"].notna()
    tm["played"] = played.astype(float)
    tm["pts"] = np.where(played, np.select([tm["gf"] > tm["ga"], tm["gf"] == tm["ga"]], [3.0, 1.0], 0.0), np.nan)
    tm["gd"] = tm["gf"] - tm["ga"]
    return tm


def shrink(total: np.ndarray | pd.Series, n: np.ndarray | pd.Series, prior: np.ndarray | pd.Series,
           k: float) -> np.ndarray:
    """Rétrécissement bayésien : (somme + k × prior) / (n + k) = poids n/(n+k) sur la moyenne observée.

    n = 0 -> prior ; prior NaN -> moyenne brute (NaN si n = 0).
    """
    total = np.asarray(total, dtype=float)
    n = np.asarray(n, dtype=float)
    prior = np.asarray(prior, dtype=float)
    total0 = np.where(n > 0, total, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (total0 + k * prior) / (n + k)
        raw = np.where(n > 0, total0 / n, np.nan)
    return np.where(np.isnan(prior), raw, out)


def asof_window(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    keys: Sequence[str],
    cols: Sequence[str],
    window: int | None = None,
    ewm_half_life: float | None = None,
    event_time: str = "dt",
    query_time: str = "dt",
) -> pd.DataFrame:
    """Statistiques des événements d'une même clé d'instant STRICTEMENT antérieur à la requête.

    events : lignes ``keys + [event_time] + cols`` (une par équipe-match joué ; NaN autorisés dans
    cols). queries : lignes ``keys + [query_time]`` (``"avail"`` / ``"cut"`` pour les résultats).
    Renvoie un DataFrame aligné sur ``queries.index`` avec, pour
    chaque col : ``{col}_sum`` et ``{col}_n`` (nombre de valeurs non manquantes) sur les ``window``
    dernières dates (toutes si None) ; ``n_rows`` (nombre de dates) ; ``last_dt`` / ``prev_dt``
    (dernière et avant-dernière dates). Avec ``ewm_half_life`` (jours), ``_sum`` et ``_n`` sont
    pondérés par 2^(-(d - d_i)/demi-vie).
    """
    keys = list(keys)
    ev = events[keys + [event_time] + list(cols)].rename(columns={event_time: "dt"})
    for c in cols:
        ev[f"{c}_n"] = ev[c].notna().astype(float)
        ev[c] = ev[c].fillna(0.0)
    ev["n_rows"] = 1.0
    val_cols = list(cols) + [f"{c}_n" for c in cols] + ["n_rows"]
    agg = ev.groupby(keys + ["dt"], sort=True)[val_cols].sum().reset_index()
    g = agg.groupby(keys, sort=False)
    if ewm_half_life is not None:
        if ewm_half_life < 7:
            raise ValueError("demi-vie < 7 jours : risque de débordement numérique")
        lam = np.log(2.0) / ewm_half_life
        t = (agg["dt"] - g["dt"].transform("min")).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        agg["_t0"] = g["dt"].transform("min")
        w = np.exp(lam * t)
        for c in val_cols:
            agg[c] = agg[c].to_numpy() * w
    for c in val_cols:
        cs = g[c].cumsum()
        if window is not None:
            cs = cs - cs.groupby([agg[k] for k in keys], sort=False).shift(window).fillna(0.0)
        agg[c] = cs
    agg["last_dt"] = agg["dt"]
    agg["prev_dt"] = g["dt"].shift(1)
    q = queries[keys + [query_time]].rename(columns={query_time: "dt"})
    q["_qid"] = np.arange(len(q))
    q = q.sort_values("dt", kind="stable")
    agg = agg.sort_values("dt", kind="stable")
    out = pd.merge_asof(q, agg.drop(columns=[]).rename(columns={"dt": "_adt"}), left_on="dt", right_on="_adt",
                        by=keys, allow_exact_matches=False, direction="backward")
    out = out.sort_values("_qid")
    if ewm_half_life is not None:
        lam = np.log(2.0) / ewm_half_life
        tq = (out["dt"] - out["_t0"]).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        decay = np.exp(-lam * tq)
        for c in val_cols:
            out[c] = out[c].to_numpy() * decay
    res = out[val_cols + ["last_dt", "prev_dt"]].reset_index(drop=True)
    for c in val_cols:
        res[c] = res[c].fillna(0.0)
    res.index = queries.index
    return res


def ratio(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray) -> np.ndarray:
    """num / den, NaN si den = 0."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def side_queries(df: pd.DataFrame, side: str, **extra: object) -> pd.DataFrame:
    """Requêtes (team, dt, cut[, extra]) pour le côté ``home`` ou ``away`` de chaque match."""
    q = pd.DataFrame({"team": df[f"{side}_team"].to_numpy(), "dt": df["dt"].to_numpy(), "cut": df["cut"].to_numpy(),
                      "league": df["league"].to_numpy(), "season": df["season"].to_numpy()})
    for k, v in extra.items():
        q[k] = v
    return q
