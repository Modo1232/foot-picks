"""Réglage et sélection des modèles, v1.1 (corrections de l'audit). N'utilise JAMAIS 2526.

Découpage (config.yaml + objection 1 de l'auditeur) :
- paramètres internes Dixon-Coles : grille évaluée sur le RÉGLAGE 1617-2122 ;
- choix de la variante (GBM / mélange, commun ou par championnat) et ablation des groupes de
  features : évalués sur la SEULE saison 2223 (``SELECT``) ; ces exécutions n'utilisent que les
  saisons <= 2223 ;
- 2324 et 2425 : PSEUDO-TEST, rapportés à la fin, rien n'y est réglé ;
- 2526 : grillée (ouverte une fois par le backtest v1) ; jamais chargée ici (filtre + assertions).
Horloge de l'information : ``info_clock="snapshot"`` (footpicks.clock) partout.
Chaque évaluation ajoute une ligne à docs/essais/configurations.jsonl (footpicks.models.trials).

Usage : PYTHONPATH=src python -m footpicks.models.tuning {dc,eval,ablation,final,effet,all}
Cache : data/models/v11/ (gitignoré) ; params.yaml écrit à l'étape ``final``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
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
from footpicks.models.trials import count_trials, log_trial

log = logging.getLogger("footpicks.models.tuning")

OUT = ROOT / "data" / "models" / "v11"
CFG = load_config()
TUNING: list[str] = CFG["seasons"]["tuning"]
VALID: list[str] = CFG["seasons"]["validation"]
SELECT: list[str] = ["2223"]  # seule saison de sélection (variante, ablation)
PSEUDO_TEST: list[str] = ["2324", "2425"]  # rapportées, jamais utilisées pour choisir
assert set(SELECT) | set(PSEUDO_TEST) == set(VALID)
DEV: list[str] = CFG["seasons"]["warmup"] + TUNING + VALID
CLOCK = "snapshot"

# Grille DC (petite, documentée) : étape 1 xi (w_xg = 0) ; étape 2 l2 × new_team_offset au meilleur xi.
XI_GRID = [0.001, 0.0015, 0.002, 0.003, 0.004]
WXG_GRID = [0.0]  # xG absents de la base (Understat hors service) : w_xg non testable, fixé à 0
L2_GRID = [0.3, 1.0, 3.0, 10.0]
OFFSET_GRID = [0.0, 0.15, 0.3]
DC_FIXED = {"refit_every_days": 7, "max_history_days": 1100, "min_train_matches": 150}
GBM_FIRST = "1718"  # 1re saison GBM prédite : entraînée sur 1516, calibrée sur 1617
GBM_CONFIG = {"seed": 0, "num_threads": 4}  # hyperparamètres : valeurs par défaut de GBMConfig (non réglés)
BLEND_SOURCES = ("dc_", "gbm_", "pin_")
MK3 = ["1x2", "ou25", "btts"]
V2_MARKER = "# ===== v2 ====="  # début de la section v2 de params.yaml (écrite par tuning_v2)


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


def _upto(df: pd.DataFrame, last: str) -> pd.DataFrame:
    return df[df["season"].astype(str).map(season_key) <= season_key(last)]


# --------------------------------------------------------------------------- Dixon-Coles (réglage)
def tune_dc(m: pd.DataFrame, n_jobs: int = 4) -> dict[str, Any]:
    """Grille DC évaluée en log loss 1X2 sur les saisons de réglage (données <= 2122 uniquement)."""
    mt = m[m["season"].isin(CFG["seasons"]["warmup"] + TUNING)]
    tg = _targets(mt)
    tg = tg[tg["season"].isin(TUNING)]
    rows = []

    def run(xi: float, w: float, l2: float, off: float) -> dict[str, Any]:
        t = time.time()
        p = walk_forward_dc(mt, xi=xi, w_xg=w, l2=l2, new_team_offset=off, n_jobs=n_jobs, mode=CLOCK, **DC_FIXED)
        common = tg.index.intersection(p.index)
        ev = evaluate(p.loc[common], tg.loc[common], "dc_")
        r = {"xi": xi, "w_xg": w, "l2": l2, "new_team_offset": off, "ll_1x2": ev["1x2"]["logloss"], "ll_ou25": ev["ou25"]["logloss"],
             "ll_btts": ev["btts"]["logloss"], "n": ev["1x2"]["n"], "sec": time.time() - t}
        log_trial("dc_grille", {"xi": xi, "w_xg": w, "l2": l2, "new_team_offset": off, **DC_FIXED, "info_clock": CLOCK},
                  {"historique": CFG["seasons"]["warmup"] + TUNING, "evaluation": TUNING},
                  {"dc": {"1x2": r["ll_1x2"], "ou25": r["ll_ou25"], "btts": r["ll_btts"]}, "n": r["n"]})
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


def get_features(m: pd.DataFrame, mode: str = CLOCK) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    from footpicks.features import FEATURE_GROUPS, build_features  # type: ignore[attr-defined]

    assert_no_holdout(m, "get_features")
    f = build_features(m, mode=mode)
    groups = {g: [c for c in cols if c in f.columns] for g, cols in FEATURE_GROUPS.items()}
    return f, groups


def run_gbm_blend(data: pd.DataFrame, fcols: list[str], gbm_per_league: bool, blend_per_league: bool,
                  gbm_cfg: dict | None = None) -> pd.DataFrame:
    seasons = sorted(data["season"].unique(), key=season_key)
    gseasons = [s for s in seasons if season_key(s) >= season_key(GBM_FIRST)]
    cols = fcols + [c for c in DC_INPUT_COLS if c in data.columns]
    gbm, _ = walk_forward_gbm(data, cols, gseasons, config_from_dict(gbm_cfg or GBM_CONFIG), per_league=gbm_per_league)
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


def _sel_sample(res: pd.DataFrame, tg: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    v = tg[tg["season"].isin(seasons)]
    return v[res.reindex(v.index)[["gbm_p_h", "blend_p_h"]].notna().all(axis=1)]


def _ll3(res: pd.DataFrame, v: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {pre.rstrip("_"): {mk: r["logloss"] for mk, r in evaluate(res, v, pre).items()} for pre in ["gbm_", "blend_"]}


def _key(gl: bool, bl: bool) -> str:
    return f"gbm_{'par_champ' if gl else 'commun'}__blend_{'par_champ' if bl else 'commun'}"


# --------------------------------------------------------------------------- sélection sur 2223
def prepare_data(m: pd.DataFrame, dcp: dict[str, Any], n_jobs: int = 4, mode: str = CLOCK, tag: str = "") -> pd.DataFrame:
    """DC walk-forward + features + Pinnacle (toutes saisons de dev : calculs causaux, sans fuite)."""
    dc = walk_forward_dc(m, n_jobs=n_jobs, mode=mode, **dcp)
    feats, groups = get_features(m, mode)
    data = build_dataset(m, {"dc": dcp, "info_clock": mode}, feats, dc=dc)
    _save(f"data{tag}.pkl", data)
    _save("groups.json", groups)
    return data


def evaluate_variants(m: pd.DataFrame, dcp: dict[str, Any], n_jobs: int = 4) -> dict[str, Any]:
    """GBM et mélange, commun vs par championnat (tous groupes de features) ; évalué sur 2223 SEULE,
    avec les seules saisons <= 2223."""
    data = _upto(prepare_data(m, dcp, n_jobs), SELECT[-1])
    groups: dict[str, list[str]] = _load("groups.json")
    tg = _targets(m)
    fcols = list(dict.fromkeys(c for g in groups.values() for c in g))
    variants = {}
    for gl, bl in [(False, False), (True, False), (False, True), (True, True)]:
        key = _key(gl, bl)
        res = run_gbm_blend(data, fcols, gl, bl)
        v = _sel_sample(res, tg, SELECT)
        variants[key] = _ll3(res, v)
        variants[key]["n"] = len(v)
        log_trial("variante", {"variante": key, "feature_groups": "all", "dc": dcp, "gbm_config": GBM_CONFIG, "info_clock": CLOCK},
                  {"entrainement": sorted(data["season"].unique(), key=season_key), "evaluation": SELECT}, variants[key])
        log.info("Variante %s : %s", key, variants[key])
    _save("variants.json", variants)
    return variants


def best_variant(variants: dict[str, Any]) -> str:
    return min(variants, key=lambda k: sum(variants[k]["blend"][mk] for mk in MK3))


def ablation(m: pd.DataFrame, gbm_per_league: bool, blend_per_league: bool, n_boot: int = 500) -> dict[str, Any]:
    """Retrait un par un des groupes de features, évalué sur 2223 seule (saisons <= 2223)."""
    data = _upto(_load("data.pkl"), SELECT[-1])
    groups: dict[str, list[str]] = _load("groups.json")
    tg = _targets(m)
    key = _key(gbm_per_league, blend_per_league)
    allcols = list(dict.fromkeys(c for g in groups.values() for c in g))
    full = run_gbm_blend(data, allcols, gbm_per_league, blend_per_league)
    v = _sel_sample(full, tg, SELECT)
    grp = matchday_groups(v.reset_index())
    base = {pre: _per_match_loss(full, v, pre, MK3) for pre in ["gbm_", "blend_"]}
    base1 = {pre: _per_match_loss(full, v, pre, ["1x2"]) for pre in ["gbm_", "blend_"]}
    seasons = {"entrainement": sorted(data["season"].unique(), key=season_key), "evaluation": SELECT}
    log_trial("ablation", {"variante": key, "retire": None, "info_clock": CLOCK}, seasons,
              {"somme_ll_3_marches": {pre: float(base[pre].mean()) for pre in base}, "n": len(v)})
    rows = []
    for g, cols in groups.items():
        keep = [c for c in allcols if c not in set(cols)]
        res = run_gbm_blend(data, keep, gbm_per_league, blend_per_league)
        r: dict[str, Any] = {"groupe": g, "n_cols": len(cols)}
        for pre in ["gbm_", "blend_"]:
            lw = _per_match_loss(res, v, pre, MK3)
            l1 = _per_match_loss(res, v, pre, ["1x2"])
            ok = lw.notna() & base[pre].notna()
            # gain = log loss SANS le groupe - log loss AVEC (positif : le groupe aide)
            r[f"{pre}gain3"] = float((lw[ok] - base[pre][ok]).mean())
            r[f"{pre}se3"] = bootstrap_diff_se(lw[ok].to_numpy(), base[pre][ok].to_numpy(), grp[ok.to_numpy()], n_boot)
            ok1 = l1.notna() & base1[pre].notna()
            r[f"{pre}gain1x2"] = float((l1[ok1] - base1[pre][ok1]).mean())
            r[f"{pre}se1x2"] = bootstrap_diff_se(l1[ok1].to_numpy(), base1[pre][ok1].to_numpy(), grp[ok1.to_numpy()], n_boot)
        r["garde"] = bool(r["blend_gain3"] > r["blend_se3"])  # même règle qu'en v1 : gain > 1 erreur type
        rows.append(r)
        log_trial("ablation", {"variante": key, "retire": g, "info_clock": CLOCK}, seasons, {k: r[k] for k in r if k not in ("groupe", "n_cols")})
        log.info("Ablation %s", r)
    res = {"rows": rows, "base": {pre: float(base[pre].mean()) for pre in base}, "variante": key}
    _save("ablation.json", res)
    return res


# --------------------------------------------------------------------------- lecture finale
def season_metrics(res: pd.DataFrame, m: pd.DataFrame, seasons: list[str], n_boot: int = 500) -> dict[str, Any]:
    """LL / Brier de dc, gbm, mélange, Pinnacle ouverture et clôture sur un échantillon commun
    (probas des 3 modèles + Pinnacle ouverture et clôture présentes), et écarts mélange - Pinnacle."""
    base = m.set_index("match_id")
    allp = res.join(market_probs(base).add_prefix("pino_")).join(market_probs(base, closing=True).add_prefix("pinc_"))
    tg = _targets(m)
    v = tg[tg["season"].isin(seasons)]
    v = v[allp.reindex(v.index)[["dc_p_h", "gbm_p_h", "blend_p_h"]].notna().all(axis=1)]
    out: dict[str, Any] = {"saisons": seasons}
    for mk, need in (("1x2", ["pino_p_h", "pinc_p_h"]), ("ou25", ["pino_p_o25", "pinc_p_o25"]), ("btts", [])):
        vv = v[allp.reindex(v.index)[need].notna().all(axis=1)] if need else v
        grp = matchday_groups(vv.reset_index())
        pres = ["dc_", "gbm_", "blend_"] + (["pino_", "pinc_"] if need else [])
        out[mk] = {pre.rstrip("_"): evaluate(allp, vv, pre, [mk]).get(mk, {}) for pre in pres}
        if need:
            lb = _per_match_loss(allp, vv, "blend_", [mk]).to_numpy()
            for ref in ("pino_", "pinc_"):
                lr = _per_match_loss(allp, vv, ref, [mk]).to_numpy()
                out[mk][f"blend_moins_{ref.rstrip('_')}_x1000"] = {
                    "ecart": 1000 * float(np.mean(lb - lr)), "se": 1000 * bootstrap_diff_se(lb, lr, grp, n_boot)}
    return out


def final(m: pd.DataFrame, best_dc: dict[str, Any], variants: dict[str, Any], abl: dict[str, Any]) -> dict[str, Any]:
    """Configuration retenue (choisie sur 2223), lecture 2223 / 2324 / 2425, écriture de params.yaml."""
    key = best_variant(variants)
    gl, bl = key.startswith("gbm_par_champ"), key.endswith("blend_par_champ")
    assert abl.get("variante") == key, "ablation faite sur une autre variante"
    kept = [r["groupe"] for r in abl["rows"] if r["garde"]]
    groups: dict[str, list[str]] = _load("groups.json")
    data = _load("data.pkl")
    fcols = list(dict.fromkeys(c for g in kept for c in groups[g]))
    res = run_gbm_blend(data, fcols, gl, bl)
    _save("res_final.pkl", res)
    metrics = {"validation_2223": season_metrics(res, m, SELECT)}
    for s in PSEUDO_TEST:
        metrics[f"pseudo_test_{s}"] = season_metrics(res, m, [s])
    metrics["pseudo_test_2324_2425"] = season_metrics(res, m, PSEUDO_TEST)
    tune = _targets(m)
    tune = tune[tune["season"].isin(TUNING)]
    metrics["tuning_dc"] = evaluate(res, tune[res.reindex(tune.index)["dc_p_h"].notna()], "dc_")
    metrics["n_essais"] = {"total": count_trials(), "selection_v1_v11": count_trials(["dc_grille", "variante", "ablation"])}
    _save("metrics_final.json", metrics)
    cfg = {"variante": key, "feature_groups": kept, "dc": dc_params(best_dc), "info_clock": CLOCK}
    for name, mt in metrics.items():
        if name.startswith(("validation", "pseudo_test")):
            log_trial("rapport", cfg, {"evaluation": mt["saisons"]}, {k: v for k, v in mt.items() if k != "saisons"},
                      note="lecture finale, configuration figée avant lecture ; aucun choix")
    params = {
        "info_clock": CLOCK,
        "dc": dc_params(best_dc),
        "gbm": {"per_league": gl, "first_season": GBM_FIRST, "feature_groups": kept, "config": dict(GBM_CONFIG)},
        "blend": {"per_league": bl, "C": 1.0, "sources": list(BLEND_SOURCES)},
    }
    header = (
        "# Paramètres FIGÉS des modèles foot-picks — v1.1 (corrections audit).\n"
        "# DC : grille sur réglage 1617-2122. Variante et groupes de features : choisis sur 2223 SEULE.\n"
        "# 2324-2425 : pseudo-test (rien n'y est réglé). 2526 : grillée (ouverte une fois en v1), jamais utilisée.\n"
        "# info_clock: snapshot = n'utiliser que les matchs terminés avant le relevé des cotes (footpicks.clock).\n"
        "# Entrée marché du mélange : Pinnacle ouverture sans marge, repli match par match sur la moyenne (1X2 et O/U).\n"
        f"# Variante retenue : {key} ; groupes de features écartés : "
        f"{[r['groupe'] for r in abl['rows'] if not r['garde']]}\n"
    )
    text = header + yaml.safe_dump(params, sort_keys=False, allow_unicode=True)
    old = PARAMS_PATH.read_text(encoding="utf-8") if PARAMS_PATH.exists() else ""
    if V2_MARKER in old:  # la section v2 (footpicks.models.tuning_v2) est conservée telle quelle
        text += "\n" + old[old.index(V2_MARKER):]
    PARAMS_PATH.write_text(text, encoding="utf-8")
    log.info("params.yaml écrit : %s", params)
    return {"params": params, "metrics": metrics, "variant": key}


def clock_effect(m: pd.DataFrame, n_jobs: int = 4) -> dict[str, Any]:
    """Effet de l'horloge : même configuration finale (params.yaml), horloge « date » (v1) contre
    « snapshot » (v1.1). Diagnostic, aucun choix."""
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = _load("groups.json")
    fcols = list(dict.fromkeys(c for g in params["gbm"]["feature_groups"] for c in groups[g]))
    gl, bl = bool(params["gbm"]["per_league"]), bool(params["blend"]["per_league"])
    snap = _load("res_final.pkl")
    data_d = prepare_data(m, params["dc"], n_jobs, mode="date", tag="_date")
    res_d = run_gbm_blend(data_d, fcols, gl, bl)
    _save("res_final_date.pkl", res_d)
    tg = _targets(m)
    out: dict[str, Any] = {}
    for name, ss in (("2223", SELECT), ("2324", ["2324"]), ("2425", ["2425"])):
        v = tg[tg["season"].isin(ss)]
        v = v[snap.reindex(v.index)[["dc_p_h", "gbm_p_h", "blend_p_h"]].notna().all(axis=1)
              & res_d.reindex(v.index)[["dc_p_h", "gbm_p_h", "blend_p_h"]].notna().all(axis=1)]
        grp = matchday_groups(v.reset_index())
        out[name] = {"n": len(v)}
        for pre in ("dc_", "gbm_", "blend_"):
            for mk in ("1x2", "ou25"):
                ls = _per_match_loss(snap, v, pre, [mk]).to_numpy()
                ld = _per_match_loss(res_d, v, pre, [mk]).to_numpy()
                out[name][f"{pre}{mk}"] = {"snapshot": float(ls.mean()), "date": float(ld.mean()),
                                            "ecart_x1000": 1000 * float(np.mean(ls - ld)),
                                            "se_x1000": 1000 * bootstrap_diff_se(ls, ld, grp)}
        log_trial("effet_horloge", {"config": "params.yaml v1.1", "comparaison": "snapshot - date"},
                  {"evaluation": ss}, out[name], note="diagnostic de l'horloge, aucun choix")
    _save("clock_effect.json", out)
    log.info("Effet de l'horloge : %s", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dc", "eval", "ablation", "final", "effet", "all"])
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    m = load_dev_matches()
    if a.stage in ("dc", "all"):
        tune_dc(m, a.n_jobs)
    best = _load("dc_grid.json")["best"]
    if a.stage in ("eval", "all"):
        evaluate_variants(m, dc_params(best), a.n_jobs)
    if a.stage in ("ablation", "final", "all"):
        variants = _load("variants.json")
        key = best_variant(variants)
        if a.stage in ("ablation", "all"):
            ablation(m, key.startswith("gbm_par_champ"), key.endswith("blend_par_champ"))
        if a.stage in ("final", "all"):
            final(m, best, variants, _load("ablation.json"))
    if a.stage in ("effet", "all"):
        clock_effect(m, a.n_jobs)


if __name__ == "__main__":
    main()
