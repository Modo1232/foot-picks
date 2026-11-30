"""Modèle LIVE : paramètres figés (params.yaml), entraîné une fois et mis en cache (data/models/live/).

Reproduit exactement ce que ``predict_walk_forward(matches, ["2627"], version=v)`` ferait pour la
saison en cours, mais en gardant les objets entraînés :

* GBM : entraîné sur les saisons <= 2425, calibré sur 2526 (règle S-2 / S-1 de ``walk_forward_gbm``) ;
* mélange : ajusté sur toutes les saisons < 2627 qui ont des probas DC et GBM walk-forward ;
* Dixon-Coles : RÉ-AJUSTÉ à chaque appel (~20 ms par championnat) sur les matchs terminés avant
  l'``info_cutoff`` du match (horloge du relevé, comme en backtest) et jamais après « maintenant ».

L'artefact ne dépend que des saisons terminées (<= 2526) : il n'a pas besoin d'être reconstruit
pendant la saison. Aucun paramètre n'est réglé ici. Ce module ne place aucun pari.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footpicks.clock import info_cutoff_of_dates, result_time
from footpicks.config import ROOT
from footpicks.data.leagues import CURRENT_SEASON
from footpicks.models.blend import BlendModel
from footpicks.models.common import PROB_COLS, market_probs, prev_season, season_key
from footpicks.models.dixon_coles import DixonColes, walk_forward_dc
from footpicks.models.gbm import GBMModel, config_from_dict, walk_forward_gbm
from footpicks.models.pipeline import DC_INPUT_COLS, build_dataset, dc_kwargs, load_params

log = logging.getLogger("footpicks.picks.model")

LIVE_DIR = ROOT / "data" / "models" / "live"
ARTIFACT_VERSION = 1


def artifact_path(version: str, live_dir: Path | None = None) -> Path:
    return Path(live_dir or LIVE_DIR) / f"model_{version}.pkl"


def _hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _feature_cols(params: dict[str, Any]) -> list[str]:
    """Features du GBM hors DC : v1 = groupe ``mkt`` (cotes d'ouverture du match), v2 = aucune."""
    groups = params["gbm"].get("feature_groups", [])
    if groups in (None, "all"):
        raise ValueError("live : feature_groups doit être une liste explicite")
    from footpicks.features import market

    cols: list[str] = []
    for g in groups:
        if g != "mkt":
            raise ValueError(f"live : groupe {g!r} non pris en charge (seul « mkt » est figé en v1)")
        cols += list(market.COLUMNS)
    return cols


def _mkt_features(df: pd.DataFrame) -> pd.DataFrame:
    from footpicks.features import market

    out = market.compute(df)
    out.index = df["match_id"].to_numpy()
    return out


def build_live_model(matches: pd.DataFrame, version: str = "v2", live_dir: Path | None = None,
                     n_jobs: int = 2, num_threads: int | None = None) -> dict[str, Any]:
    """Entraîne et met en cache l'artefact live. ``matches`` : base complète (2627 ignorée)."""
    t0 = time.perf_counter()
    params = load_params(version=version)
    m = matches[matches["season"].astype(str).map(season_key) < season_key(CURRENT_SEASON)].copy()
    m["season"] = m["season"].astype(str)
    seasons = sorted(m["season"].unique(), key=season_key)
    live_dir = Path(live_dir or LIVE_DIR)
    live_dir.mkdir(parents=True, exist_ok=True)
    dkw = dc_kwargs(params)
    dc_cache = live_dir / f"dc_hist_{_hash(dkw)}_{len(m)}.pkl"
    if dc_cache.exists():
        dc = pd.read_pickle(dc_cache)
    else:
        log.info("Dixon-Coles walk-forward sur %d matchs (une seule fois, mis en cache)", len(m))
        dc = walk_forward_dc(m, n_jobs=n_jobs, **dkw)
        dc.to_pickle(dc_cache)
    fcols = _feature_cols(params)
    feats = _mkt_features(m)[fcols] if fcols else None
    data = build_dataset(m, params, feats, dc=dc)
    gp = params["gbm"]
    gcfg = dict(gp.get("config") or {})
    if num_threads is not None:  # pas un réglage : évite l'attente active OpenMP si un autre calcul tourne
        gcfg["num_threads"] = int(num_threads)
    cfg = config_from_dict(gcfg)
    cols = fcols + [c for c in DC_INPUT_COLS if c in data.columns]
    first = gp.get("first_season", seasons[2])
    gbm_seasons = [s for s in seasons if season_key(s) >= season_key(first)]
    gbm_wf, _ = walk_forward_gbm(data, cols, gbm_seasons, cfg, per_league=bool(gp.get("per_league", False)))
    calib_s = seasons[-1]
    train_s = seasons[:-1]
    d = data.copy()
    d["date"] = pd.to_datetime(d["date"])
    train = d[d["season"].isin(train_s)].reset_index(drop=True)
    calib = d[d["season"] == calib_s].reset_index(drop=True)
    gbm = GBMModel(cols, cfg, per_league=bool(gp.get("per_league", False))).fit(train, calib)
    dd = data.join(gbm_wf, on="match_id")
    bp = params["blend"]
    sources = tuple(bp.get("sources", ["dc_", "gbm_", "pin_"]))
    prior = dd[dd[[s + "p_h" for s in sources if s != "pin_"]].notna().all(axis=1)]
    blend = BlendModel(sources, float(bp.get("C", 1.0)), bool(bp.get("per_league", False))).fit(prior)
    art = {
        "artifact_version": ARTIFACT_VERSION, "version": version, "params": params, "feature_cols": cols,
        "gbm": gbm, "blend": blend, "gbm_train_seasons": train_s, "gbm_calib_season": calib_s,
        "blend_seasons": sorted(prior["season"].unique(), key=season_key),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"), "n_matches": len(m),
        "seconds": round(time.perf_counter() - t0, 1), "num_threads": gcfg.get("num_threads"),
    }
    p = artifact_path(version, live_dir)
    with open(p, "wb") as f:
        pickle.dump(art, f)
    log.info("modèle live %s construit en %.0f s -> %s", version, art["seconds"], p)
    return art


def load_live_model(version: str = "v2", matches: pd.DataFrame | None = None, live_dir: Path | None = None,
                    build_if_missing: bool = True) -> dict[str, Any]:
    p = artifact_path(version, live_dir)
    if p.exists():
        with open(p, "rb") as f:
            art = pickle.load(f)
        if art.get("artifact_version") == ARTIFACT_VERSION and art.get("params") == load_params(version=version):
            return art
        log.warning("artefact %s périmé (paramètres changés) : reconstruction", p.name)
    if not build_if_missing or matches is None:
        raise FileNotFoundError(f"modèle live {version} absent ({p}) : lancer `python -m footpicks train`")
    return build_live_model(matches, version, live_dir)


# --------------------------------------------------------------------------- prédiction
def dc_live(history: pd.DataFrame, upcoming: pd.DataFrame, params: dict[str, Any],
            now: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Dixon-Coles des matchs à venir, un ajustement par (championnat, cutoff).

    cutoff = min(info_cutoff(date du match), maintenant) — heure de Londres naïve comme ``kickoff``.
    Renvoie (probas dc_ indexées par match_id, fits par championnat pour les facteurs)."""
    dkw = dc_kwargs(params)
    out, fits = [], {}
    hist = history.copy()
    hist["_d"] = pd.to_datetime(hist["date"].astype(str).str[:10])
    hist["_avail"] = result_time(hist).to_numpy()
    played = hist.dropna(subset=["fthg", "ftag"])
    up = upcoming.copy()
    up["_cut"] = np.minimum(info_cutoff_of_dates(up["date"]), np.datetime64(now.tz_localize(None) if now.tzinfo else now, "ns"))
    for (lg, cut), part in up.groupby(["league", "_cut"], sort=True):
        cut = pd.Timestamp(cut)
        lo = cut.normalize() - pd.Timedelta(days=int(dkw["max_history_days"]))
        pl = played[played["league"] == lg]
        train = pl[(pl["_avail"] < cut) & (pl["_d"] >= lo)]
        if len(train) < int(dkw["min_train_matches"]):
            log.warning("DC %s : historique insuffisant (%d matchs)", lg, len(train))
            continue
        season = str(part["season"].iloc[0])
        prev = hist[(hist["league"] == lg) & (hist["season"].astype(str) == prev_season(season))]
        prev_teams = set(prev["home_team"]) | set(prev["away_team"])
        teams_train = set(train["home_team"]) | set(train["away_team"])
        new = (teams_train - prev_teams) if prev_teams else set()
        model = DixonColes(xi=dkw["xi"], w_xg=dkw["w_xg"], l2=dkw["l2"], new_team_offset=dkw["new_team_offset"])
        model.fit(train, ref_date=cut.normalize(), new_teams=new)
        known = set(model.fit_.teams)
        part = part[part["home_team"].isin(known) & part["away_team"].isin(known)]
        if part.empty:
            continue
        pr = model.predict_proba(part)
        pr.index = part["match_id"].to_numpy()
        out.append(pr)
        fits[lg] = model.fit_
    if not out:
        return pd.DataFrame(columns=["dc_" + c for c in PROB_COLS + ["lam_h", "lam_a"]]), fits
    return pd.concat(out).add_prefix("dc_"), fits


def predict_live(art: dict[str, Any], history: pd.DataFrame, upcoming: pd.DataFrame,
                 now: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Probas des matchs à venir : colonnes dc_, gbm_, pin_, blend_ (indexées par match_id).

    ``upcoming`` : match_id, league, season, date, home_team, away_team + cotes d'ouverture
    relevées en direct au format football-data (ps_*, p_o25/p_u25 Pinnacle ; avg_* moyenne)."""
    params = art["params"]
    dc, fits = dc_live(history, upcoming, params, now)
    base = upcoming.set_index("match_id", drop=False)
    base = base.loc[base.index.isin(dc.index)]
    if base.empty:
        return pd.DataFrame(), fits
    d = base.join(dc)
    pin = market_probs(base, fallback_avg=True).add_prefix("pin_")
    d = d.join(pin)
    fc = [c for c in art["feature_cols"] if not c.startswith("dc_")]
    if fc:
        d = d.join(_mkt_features(base.reset_index(drop=True))[fc])
    g = art["gbm"].predict_proba(d).add_prefix("gbm_")
    d = d.join(g)
    b = art["blend"].predict_proba(d).add_prefix("blend_")
    d = d.join(b)
    keep = [c for c in d.columns if c.startswith(("dc_", "gbm_", "pin_", "blend_"))]
    return d[keep].astype(float), fits


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - entraînement réel
    import argparse

    from footpicks.data import load_matches

    ap = argparse.ArgumentParser(description="Construit le modèle live (cache data/models/live/)")
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=None, help="fils LightGBM (défaut : params.yaml)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    art = build_live_model(load_matches(), a.version, n_jobs=a.n_jobs, num_threads=a.threads)
    print(f"modèle live {a.version} : {art['seconds']} s, GBM {art['gbm_train_seasons'][0]}-"
          f"{art['gbm_train_seasons'][-1]} calibré {art['gbm_calib_season']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
