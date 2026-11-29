"""Réglage et validation des modèles (réglage 1617-2122, validation 2223-2425). N'utilise JAMAIS 2526.

Usage : PYTHONPATH=src python -m footpicks.models.tuning {dc,eval,ablation,final,all}
Résultats : data/models/*.json|pkl (cache, gitignoré) ; params.yaml écrit à l'étape `final`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from footpicks.config import ROOT, load_config
from footpicks.models.blend import walk_forward_blend
from footpicks.models.common import (
    MARKETS,
    assert_no_holdout,
    bootstrap_diff_se,
    evaluate,
    filter_dev,
    logloss_rows,
    market_probs,
    matchday_groups,
    outcome_targets,
    season_key,
)
from footpicks.models.dixon_coles import walk_forward_dc
from footpicks.models.gbm import config_from_dict, walk_forward_gbm
from footpicks.models.pipeline import DC_INPUT_COLS, PARAMS_PATH, build_dataset

log = logging.getLogger("footpicks.models.tuning")

OUT = ROOT / "data" / "models"
CFG = load_config()
TUNING: list[str] = CFG["seasons"]["tuning"]
VALID: list[str] = CFG["seasons"]["validation"]
DEV: list[str] = CFG["seasons"]["warmup"] + TUNING + VALID

# Grille DC (petite, documentée) : étape 1 xi × w_xg ; étape 2 l2 × new_team_offset au meilleur (xi, w_xg).
XI_GRID = [0.001, 0.0015, 0.002, 0.003, 0.004]
WXG_GRID = [0.0]  # xG absents de la base (Understat hors service) : w_xg non testable, fixé à 0. Grille prévue : [0, .25, .5, .75, 1]
L2_GRID = [0.3, 1.0, 3.0, 10.0]
OFFSET_GRID = [0.0, 0.15, 0.3]
DC_FIXED = {"refit_every_days": 7, "max_history_days": 1100, "min_train_matches": 150}
GBM_FIRST = "1718"  # 1re saison GBM prédite : entraînée sur 1516, calibrée sur 1617
BLEND_SOURCES = ("dc_", "gbm_", "pin_")


def load_dev_matches() -> pd.DataFrame:
    """Matchs de développement : 1516-2425. 2526 (et 2627) filtrées dès le chargement + assertion."""
    from footpicks.data import load_matches  # type: ignore[attr-defined]

    m = load_matches(seasons=DEV)
    m = filter_dev(m)
    m = m[m["season"].astype(str).isin(DEV)].copy()
    assert_no_holdout(m, "load_dev_matches")
    assert "2526" not in set(m["season"].astype(str))
    m["season"] = m["season"].astype(str)
    m["date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
    log.info("Matchs de développement : %d (%s)", len(m), sorted(m["season"].unique(), key=season_key))
    return m


def _save(name: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if name.endswith(".json"):
        (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    else:
        pd.to_pickle(obj, OUT / name)


def _load(name: str) -> Any:
    p = OUT / name
    if name.endswith(".json"):
        return json.loads(p.read_text(encoding="utf-8"))
    return pd.read_pickle(p)


def _targets(m: pd.DataFrame) -> pd.DataFrame:
    base = m.set_index("match_id")
    return outcome_targets(base).join(base[["league", "season", "date"]])


def tune_dc(m: pd.DataFrame, n_jobs: int = 4) -> dict[str, Any]:
    """Grille DC évaluée en log loss 1X2 sur les saisons de réglage (données <= 2122 uniquement)."""
    mt = m[m["season"].isin(CFG["seasons"]["warmup"] + TUNING)]
    tg = _targets(mt)
    tg = tg[tg["season"].isin(TUNING)]
    rows = []

    def run(xi: float, w: float, l2: float, off: float) -> dict[str, Any]:
        t = time.time()
        p = walk_forward_dc(mt, xi=xi, w_xg=w, l2=l2, new_team_offset=off, n_jobs=n_jobs, **DC_FIXED)
        common = tg.index.intersection(p.index)
        ev = evaluate(p.loc[common], tg.loc[common], "dc_")
        r = {"xi": xi, "w_xg": w, "l2": l2, "new_team_offset": off, "ll_1x2": ev["1x2"]["logloss"], "ll_ou25": ev["ou25"]["logloss"], "ll_btts": ev["btts"]["logloss"], "n": ev["1x2"]["n"], "sec": time.time() - t}
        log.info("DC %s", r)
        return r

    for xi, w in itertools.product(XI_GRID, WXG_GRID):
        rows.append(run(xi, w, 1.0, 0.0))
    best = min(rows, key=lambda r: r["ll_1x2"])
    for l2, off in itertools.product(L2_GRID, OFFSET_GRID):
        if (l2, off) == (1.0, 0.0):
            continue
        rows.append(run(best["xi"], best["w_xg"], l2, off))
    best = min(rows, key=lambda r: r["ll_1x2"])
    res = {"grid": rows, "best": best}
    _save("dc_grid.json", res)
    return res


def dc_params(best: dict[str, Any]) -> dict[str, Any]:
    return {**DC_FIXED, **{k: best[k] for k in ("xi", "w_xg", "l2", "new_team_offset")}}


def get_features(m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    from footpicks.features import FEATURE_GROUPS, build_features  # type: ignore[attr-defined]

    assert_no_holdout(m, "get_features")
    f = build_features(m)
    groups = {g: [c for c in cols if c in f.columns] for g, cols in FEATURE_GROUPS.items()}
    return f, groups


def run_gbm_blend(data: pd.DataFrame, fcols: list[str], gbm_per_league: bool, blend_per_league: bool, gbm_cfg: dict | None = None) -> pd.DataFrame:
    seasons = sorted(data["season"].unique(), key=season_key)
    gseasons = [s for s in seasons if season_key(s) >= season_key(GBM_FIRST)]
    cols = fcols + [c for c in DC_INPUT_COLS if c in data.columns]
    gbm, _ = walk_forward_gbm(data, cols, gseasons, config_from_dict(gbm_cfg), per_league=gbm_per_league)
    d = data.join(gbm, on="match_id")
    bseasons = [s for s in seasons if season_key(s) > season_key(GBM_FIRST)]
    blend = walk_forward_blend(d, bseasons, BLEND_SOURCES, 1.0, blend_per_league)
    return d.join(blend, on="match_id").set_index("match_id")


def _per_match_loss(probs: pd.DataFrame, tg: pd.DataFrame, prefix: str, markets: list[str]) -> pd.Series:
    """Somme des log loss des marchés demandés, par match (NaN si une proba manque)."""
    tot = pd.Series(0.0, index=tg.index)
    for mk in markets:
        cols = [prefix + c for c in MARKETS[mk]]
        p = probs.reindex(tg.index)[cols].to_numpy(dtype=float)
        tcol = {"1x2": "y_1x2", "ou25": "y_o25", "btts": "y_btts"}[mk]
        y = tg[tcol].to_numpy(dtype=float)
        if mk != "1x2":
            y = 1 - y
        ll = np.full(len(y), np.nan)
        ok = ~(np.isnan(p).any(axis=1) | np.isnan(y))
        ll[ok] = logloss_rows(p[ok], y[ok])
        tot = tot + ll
    return tot


def full_metrics(res: pd.DataFrame, tg: pd.DataFrame, m: pd.DataFrame) -> dict[str, Any]:
    """Log loss / Brier par modèle, marché, championnat et global sur la validation."""
    base = m.set_index("match_id")
    pin_o = market_probs(base).add_prefix("pino_")
    pin_c = market_probs(base, closing=True).add_prefix("pinc_")
    allp = res.join(pin_o).join(pin_c)
    v = tg[tg["season"].isin(VALID)]
    # échantillon commun : toutes les probas DC/GBM/mélange présentes
    v = v[allp.reindex(v.index)[["dc_p_h", "gbm_p_h", "blend_p_h"]].notna().all(axis=1)]
    out: dict[str, Any] = {}
    for scope, vv in [("ALL", v)] + [(lg, v[v["league"] == lg]) for lg in sorted(v["league"].unique())]:
        out[scope] = {}
        for pre in ["dc_", "gbm_", "blend_", "pino_", "pinc_"]:
            out[scope][pre.rstrip("_")] = evaluate(allp, vv, pre)
    # sous-échantillon où Pinnacle ouverture existe (comparaison à armes égales)
    vp = v[allp.reindex(v.index)[["pino_p_h", "pinc_p_h"]].notna().all(axis=1)]
    out["ALL_with_pin_1x2"] = {pre.rstrip("_"): evaluate(allp, vp, pre, ["1x2"]) for pre in ["dc_", "gbm_", "blend_", "pino_", "pinc_"]}
    vo = v[allp.reindex(v.index)[["pino_p_o25", "pinc_p_o25"]].notna().all(axis=1)]
    out["ALL_with_pin_ou25"] = {pre.rstrip("_"): evaluate(allp, vo, pre, ["ou25"]) for pre in ["dc_", "gbm_", "blend_", "pino_", "pinc_"]}
    return out


def evaluate_variants(m: pd.DataFrame, dcp: dict[str, Any], n_jobs: int = 4) -> dict[str, Any]:
    """DC final + features ; GBM et mélange commun vs par championnat ; métriques en validation."""
    params = {"dc": dcp}
    dc = walk_forward_dc(m, n_jobs=n_jobs, **dcp)
    _save("dc_wf.pkl", dc)
    feats, groups = get_features(m)
    data = build_dataset(m, params, feats, dc=dc)
    _save("data.pkl", data)
    _save("groups.json", groups)
    tg = _targets(m)
    fcols = [c for g in groups.values() for c in g]
    fcols = list(dict.fromkeys(fcols)) or list(feats.columns)
    variants = {}
    for gl, bl in [(False, False), (True, False), (False, True), (True, True)]:
        key = f"gbm_{'par_champ' if gl else 'commun'}__blend_{'par_champ' if bl else 'commun'}"
        res = run_gbm_blend(data, fcols, gl, bl)
        _save(f"res_{key}.pkl", res)
        v = tg[tg["season"].isin(VALID)]
        v = v[res.reindex(v.index)[["gbm_p_h", "blend_p_h"]].notna().all(axis=1)]
        variants[key] = {pre: {mk: r["logloss"] for mk, r in evaluate(res, v, pre).items()} for pre in ["gbm_", "blend_"]}
        log.info("Variante %s : %s", key, variants[key])
    _save("variants.json", variants)
    return variants


def ablation(m: pd.DataFrame, gbm_per_league: bool, blend_per_league: bool, n_boot: int = 500) -> dict[str, Any]:
    data = _load("data.pkl")
    groups: dict[str, list[str]] = _load("groups.json")
    tg = _targets(m)
    v = tg[tg["season"].isin(VALID)]
    allcols = list(dict.fromkeys(c for g in groups.values() for c in g))
    full = run_gbm_blend(data, allcols, gbm_per_league, blend_per_league)
    v = v[full.reindex(v.index)[["gbm_p_h", "blend_p_h"]].notna().all(axis=1)]
    grp = matchday_groups(v.reset_index())
    mk3 = ["1x2", "ou25", "btts"]
    base = {pre: _per_match_loss(full, v, pre, mk3) for pre in ["gbm_", "blend_"]}
    base1 = {pre: _per_match_loss(full, v, pre, ["1x2"]) for pre in ["gbm_", "blend_"]}
    rows = []
    for g, cols in groups.items():
        keep = [c for c in allcols if c not in set(cols)]
        res = run_gbm_blend(data, keep, gbm_per_league, blend_per_league)
        r: dict[str, Any] = {"groupe": g, "n_cols": len(cols)}
        for pre in ["gbm_", "blend_"]:
            lw = _per_match_loss(res, v, pre, mk3)
            l1 = _per_match_loss(res, v, pre, ["1x2"])
            ok = lw.notna() & base[pre].notna()
            # gain = log loss SANS le groupe - log loss AVEC (positif : le groupe aide)
            r[f"{pre}gain3"] = float((lw[ok] - base[pre][ok]).mean())
            r[f"{pre}se3"] = bootstrap_diff_se(lw[ok].to_numpy(), base[pre][ok].to_numpy(), grp[ok.to_numpy()], n_boot)
            ok1 = l1.notna() & base1[pre].notna()
            r[f"{pre}gain1x2"] = float((l1[ok1] - base1[pre][ok1]).mean())
            r[f"{pre}se1x2"] = bootstrap_diff_se(l1[ok1].to_numpy(), base1[pre][ok1].to_numpy(), grp[ok1.to_numpy()], n_boot)
        r["garde"] = bool(r["blend_gain3"] > r["blend_se3"])
        rows.append(r)
        log.info("Ablation %s", r)
    res = {"rows": rows, "base": {pre: float(base[pre].mean()) for pre in base}}
    _save("ablation.json", res)
    return res


def final(m: pd.DataFrame, best_dc: dict[str, Any], variants: dict[str, Any], abl: dict[str, Any]) -> dict[str, Any]:
    """Configuration retenue, métriques de validation finales, écriture de params.yaml."""
    key = min(variants, key=lambda k: variants[k]["blend_"]["1x2"] + variants[k]["blend_"]["ou25"] + variants[k]["blend_"]["btts"])
    gl, bl = key.startswith("gbm_par_champ"), key.endswith("blend_par_champ")
    kept = [r["groupe"] for r in abl["rows"] if r["garde"]]
    groups: dict[str, list[str]] = _load("groups.json")
    data = _load("data.pkl")
    fcols = list(dict.fromkeys(c for g in kept for c in groups[g]))
    res = run_gbm_blend(data, fcols, gl, bl)
    _save("res_final.pkl", res)
    tg = _targets(m)
    metrics = full_metrics(res, tg, m)
    tune = tg[tg["season"].isin(TUNING)]
    metrics["tuning_dc"] = evaluate(res, tune[res.reindex(tune.index)["dc_p_h"].notna()], "dc_")
    _save("metrics_final.json", metrics)
    params = {
        "dc": dc_params(best_dc),
        "gbm": {"per_league": gl, "first_season": GBM_FIRST, "feature_groups": kept, "config": {}},
        "blend": {"per_league": bl, "C": 1.0, "sources": list(BLEND_SOURCES)},
    }
    header = (
        "# Paramètres FIGÉS des modèles foot-picks (choisis sur réglage 1617-2122 / validation 2223-2425).\n"
        "# Ne plus modifier : utilisés tels quels par predict_walk_forward (agent BACKTEST, saison 2526).\n"
        f"# Variante retenue : {key} ; groupes de features écartés : "
        f"{[r['groupe'] for r in abl['rows'] if not r['garde']]}\n"
    )
    PARAMS_PATH.write_text(header + yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log.info("params.yaml écrit : %s", params)
    return {"params": params, "metrics": metrics, "variant": key}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dc", "eval", "ablation", "final", "all"])
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    m = load_dev_matches()
    if a.stage in ("dc", "all"):
        tune_dc(m, a.n_jobs)
    best = _load("dc_grid.json")["best"]
    if a.stage in ("eval", "all"):
        evaluate_variants(m, dc_params(best), a.n_jobs)
    variants = _load("variants.json") if a.stage in ("ablation", "final", "all") else None
    if a.stage in ("ablation", "all"):
        assert variants is not None
        key = min(variants, key=lambda k: sum(variants[k]["blend_"].values()))
        ablation(m, key.startswith("gbm_par_champ"), key.endswith("blend_par_champ"))
    if a.stage in ("final", "all"):
        assert variants is not None
        final(m, best, variants, _load("ablation.json"))


if __name__ == "__main__":
    main()
