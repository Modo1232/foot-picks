"""Chaîne complète walk-forward DC -> GBM -> mélange, avec paramètres figés (params.yaml).

`predict_walk_forward(matches, seasons, config)` est le point d'entrée de l'agent BACKTEST.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from footpicks.clock import info_cutoff, result_time
from footpicks.models.blend import walk_forward_blend
from footpicks.models.common import PROB_COLS, market_probs, season_key
from footpicks.models.dixon_coles import walk_forward_dc
from footpicks.models.gbm import config_from_dict, walk_forward_gbm

log = logging.getLogger("footpicks.models.pipeline")

PARAMS_PATH = Path(__file__).with_name("params.yaml")
DC_INPUT_COLS = ["dc_p_h", "dc_p_d", "dc_p_a", "dc_p_o25", "dc_p_btts_y", "dc_lam_h", "dc_lam_a"]
META_COLS = ["match_id", "league", "season", "date", "home_team", "away_team", "fthg", "ftag"]


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_params(config: dict[str, Any] | None) -> dict[str, Any]:
    if config and "dc" in config:
        return config
    if config and isinstance(config.get("models"), dict) and "params" in config["models"]:
        return load_params(config["models"]["params"])
    return load_params()


def info_clock(params: dict[str, Any]) -> str:
    """Horloge de l'information : "snapshot" (relevé des cotes, v1.1, défaut) ou "date" (v1)."""
    mode = str(params.get("info_clock", "snapshot"))
    if mode not in ("snapshot", "date"):
        raise ValueError(f"info_clock inconnu : {mode!r}")
    return mode


def dc_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    keys = ["refit_every_days", "xi", "w_xg", "l2", "new_team_offset", "max_history_days", "min_train_matches"]
    out = {k: params["dc"][k] for k in keys if k in params["dc"]}
    out["mode"] = info_clock(params)
    return out


def select_feature_cols(features: pd.DataFrame, groups: dict[str, list[str]] | None, keep: list[str] | str | None) -> list[str]:
    """Colonnes de features des groupes retenus (`keep`='all' ou None : toutes)."""
    if keep in (None, "all") or not groups:
        return list(features.columns)
    cols: list[str] = []
    for g in keep:
        cols += [c for c in groups.get(g, []) if c in features.columns]
    return list(dict.fromkeys(cols))


def build_dataset(
    matches: pd.DataFrame,
    params: dict[str, Any],
    features: pd.DataFrame | None = None,
    dc: pd.DataFrame | None = None,
    n_jobs: int = 4,
) -> pd.DataFrame:
    """Une ligne par match : méta (dont ``result_time`` / ``info_cutoff``, cf. footpicks.clock) + features
    + probas DC walk-forward + Pinnacle ouverture sans marge (pin_)."""
    m = matches.copy()
    m["season"] = m["season"].astype(str)
    if dc is None:
        dc = walk_forward_dc(m, n_jobs=n_jobs, **dc_kwargs(params))
    base = m.set_index("match_id", drop=False)
    pin = market_probs(base, fallback_avg=True).add_prefix("pin_")  # Pinnacle, sinon moyenne (1X2 et O/U)
    clock = pd.DataFrame({"result_time": result_time(base), "info_cutoff": info_cutoff(base)}, index=base.index)
    parts = [base[[c for c in META_COLS if c in base.columns]], clock, dc.reindex(base.index), pin]
    if features is not None:
        f = features.reindex(base.index)
        f = f[[c for c in f.columns if c not in set(META_COLS) and not c.startswith(("dc_", "gbm_", "blend_", "pin_"))]]
        parts.append(f)
    out = pd.concat(parts, axis=1)
    out.index.name = None
    return out


def run_models(
    data: pd.DataFrame,
    seasons: list[str],
    params: dict[str, Any],
    feature_cols: list[str],
) -> pd.DataFrame:
    """GBM puis mélange walk-forward sur un dataset construit par build_dataset."""
    all_seasons = sorted(data["season"].unique(), key=season_key)
    target_max = max(season_key(s) for s in seasons)
    gp = params["gbm"]
    first = gp.get("first_season", all_seasons[2] if len(all_seasons) > 2 else all_seasons[-1])
    gbm_seasons = [s for s in all_seasons if season_key(first) <= season_key(s) <= target_max]
    cols = feature_cols + [c for c in DC_INPUT_COLS if c in data.columns]
    gbm, _ = walk_forward_gbm(data, cols, gbm_seasons, config_from_dict(gp.get("config")), per_league=bool(gp.get("per_league", False)))
    d = data.join(gbm, on="match_id")
    bp = params["blend"]
    blend = walk_forward_blend(d, seasons, tuple(bp.get("sources", ["dc_", "gbm_", "pin_"])), float(bp.get("C", 1.0)), bool(bp.get("per_league", False)))
    d = d.join(blend, on="match_id")
    cols_out = [f"{p}{c}" for p in ("dc_", "gbm_", "blend_") for c in PROB_COLS]
    out = d[d["season"].isin(seasons)].set_index("match_id")
    for c in cols_out:
        if c not in out.columns:
            out[c] = np.nan
    return out[cols_out].astype(float)


def predict_walk_forward(
    matches: pd.DataFrame,
    seasons: list[str],
    config: dict[str, Any] | None = None,
    build_features: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    feature_groups: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Probabilités walk-forward des saisons demandées, indexées par match_id.

    Colonnes : dc_/gbm_/blend_ × p_h p_d p_a p_o25 p_u25 p_btts_y p_btts_n. Chaque prédiction
    n'utilise que des matchs TERMINÉS avant son ``info_cutoff`` (relevé de ses cotes d'ouverture,
    footpicks.clock ; features et DC ré-ajusté à chaque relevé ; GBM : saisons <= S-2 + calibration
    S-1 ; mélange : saisons < S ; assertions à l'appui). ``params["info_clock"] = "date"`` : règle v1. Paramètres figés : params.yaml
    (ou `config` s'il contient les clés dc/gbm/blend). Seuls les matchs des saisons <= max(seasons)
    sont utilisés.
    """
    params = _resolve_params(config)
    m = matches.copy()
    m["season"] = m["season"].astype(str)
    smax = max(season_key(s) for s in seasons)
    m = m[m["season"].map(season_key) <= smax]
    if build_features is None:
        from functools import partial

        from footpicks.features import build_features as bf  # type: ignore[attr-defined]

        build_features = partial(bf, mode=info_clock(params))
    if feature_groups is None:
        try:
            from footpicks.features import FEATURE_GROUPS  # type: ignore[attr-defined]

            feature_groups = FEATURE_GROUPS
        except ImportError:
            feature_groups = None
    feats = build_features(m)
    fcols = select_feature_cols(feats, feature_groups, params["gbm"].get("feature_groups", "all"))
    data = build_dataset(m, params, feats[fcols])
    out = run_models(data, list(seasons), params, fcols)
    log.info("predict_walk_forward : %d matchs, saisons %s", len(out), list(seasons))
    return out
