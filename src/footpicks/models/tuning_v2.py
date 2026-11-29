"""Étape v2 : modèle « sans marché », ablation des groupes v2, apport des absences. N'utilise JAMAIS 2526.

Protocole (v1.1, docs/CONTRAT.md) : sélection sur 2223 SEULE ; 2324-2425 = pseudo-test ; 2526 grillée.
Horloge ``snapshot`` (footpicks.clock) partout. Chaque évaluation est journalisée (``log_trial``, version v2).

* ``ablation`` : modèle sans marché = Dixon-Coles + GBM sur les features NON-marché (ni ``mkt_`` ni
  ``mktmove_`` ni aucune cote), puis mélange logistique DC + GBM (``nomkt_``). Retrait un par un des
  groupes ; un groupe est GARDÉ ssi gain 1X2 du mélange sans marché > 2 e.t. (bootstrap par journée) sur
  2223 ET gain >= 0 en pseudo-test. Critère fixé avant toute exécution : log loss 1X2 de ``nomkt_``.
* ``abs`` : groupe ``abs_`` (absences, date de publication inconnue -> relevé tardif seulement), couvert
  sur 2324 (hors SA) et 2425, 0 % en 2223 : la règle ne peut PAS être appliquée (pas de sélection possible).
  Diagnostic sur les seuls matchs couverts : surcouche logistique [logits de base (+ abs_)] ajustée sur les
  matchs couverts de 2324, évaluée sur ceux de 2425 ; avec / sans abs_ sur les MÊMES matchs.
* ``final`` : lectures du modèle sans marché et du mélange avec Pinnacle (repli moyenne) contre Pinnacle
  ouverture / clôture et la moyenne du marché, sur 2223, 2324-2425 et chacune des 7 saisons 1819-2425 ;
  écriture de la section ``v2`` de params.yaml (la v1 reste intacte).

Usage : PYTHONPATH=src python -m footpicks.models.tuning_v2 {ablation,abs,final,all}
Cache : data/models/v2/ (gitignoré). Réutilise data/models/v11/data.pkl (même DC, même horloge).
"""
from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from footpicks.config import ROOT
from footpicks.features import FEATURE_GROUPS, MARKET_GROUPS
from footpicks.models.blend import walk_forward_blend
from footpicks.models.common import (
    assert_no_holdout,
    bootstrap_diff_se,
    devig,
    logloss_rows,
    market_probs,
    matchday_groups,
    outcome_targets,
    season_key,
    to_logits_multi,
)
from footpicks.models.dixon_coles import walk_forward_dc
from footpicks.models.gbm import config_from_dict, walk_forward_gbm
from footpicks.models.pipeline import DC_INPUT_COLS, PARAMS_PATH, build_dataset, load_params
from footpicks.models.trials import count_trials, log_trial
from footpicks.models.tuning import GBM_CONFIG, GBM_FIRST, V2_MARKER, _per_match_loss, _targets, get_features, load_dev_matches

log = logging.getLogger("footpicks.models.tuning_v2")

OUT = ROOT / "data" / "models" / "v2"
V11_DATA = ROOT / "data" / "models" / "v11" / "data.pkl"
SELECT, PSEUDO = ["2223"], ["2324", "2425"]
OOS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425"]  # mélange hors échantillon (ajusté sur < S)
CLOCK = "snapshot"
NOMKT_SOURCES = ("dc_", "gbm_")
MIX_SOURCES = ("dc_", "gbm_", "pin_")
# xg : NaN partout (Understat) -> non testé, exclu ; abs / lineup / mktmove : relevé tardif, hors modèle du vendredi
CANDIDATES = [g for g in FEATURE_GROUPS if g not in MARKET_GROUPS and g != "xg"]
ABS_COLS = ["abs_home_missing", "abs_away_missing", "abs_home_new", "abs_away_new", "abs_home_susp", "abs_away_susp"]
CRITERION = "nomkt_ log loss 1X2"


def _save(name: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if name.endswith(".json"):
        (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    else:
        pd.to_pickle(obj, OUT / name)


def _load(name: str) -> Any:
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if name.endswith(".json") else pd.read_pickle(p)


def load_data(m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """DC walk-forward + features + Pinnacle (repli moyenne) de 1516-2425 : cache v1.1 si présent."""
    dcp = load_params()["dc"]
    if V11_DATA.exists():
        data = pd.read_pickle(V11_DATA)
    else:
        dc = walk_forward_dc(m, n_jobs=4, mode=CLOCK, **dcp)
        feats, _ = get_features(m, CLOCK)
        data = build_dataset(m, {"dc": dcp, "info_clock": CLOCK}, feats, dc=dc)
    assert_no_holdout(data, "tuning_v2")
    groups = {g: [c for c in FEATURE_GROUPS[g] if c in data.columns] for g in CANDIDATES}
    return data, groups


def run_nomkt(data: pd.DataFrame, fcols: list[str]) -> pd.DataFrame:
    """GBM sans cotes (features non-marché + entrées DC), mélange sans marché ``nomkt_`` et mélange
    avec Pinnacle/moyenne ``mix_`` ; walk-forward (GBM <= S-2 + calibration S-1 ; mélanges < S)."""
    assert not any(c.startswith(("mkt_", "mktmove_", "pin_", "abs_", "lineup_")) for c in fcols)
    seasons = sorted(data["season"].unique(), key=season_key)
    gseasons = [s for s in seasons if season_key(s) >= season_key(GBM_FIRST)]
    gbm, _ = walk_forward_gbm(data, fcols + [c for c in DC_INPUT_COLS if c in data.columns], gseasons, config_from_dict(GBM_CONFIG))
    d = data.join(gbm, on="match_id")
    bseasons = [s for s in seasons if season_key(s) > season_key(GBM_FIRST)]
    nm = walk_forward_blend(d, bseasons, NOMKT_SOURCES, 1.0, False, prefix="nomkt_")
    mix = walk_forward_blend(d, bseasons, MIX_SOURCES, 1.0, False, prefix="mix_")
    return d.join(nm, on="match_id").join(mix, on="match_id").set_index("match_id")


def _gain(res_with: pd.DataFrame, res_without: pd.DataFrame, tg: pd.DataFrame, seasons: list[str], pre: str, mk: list[str]) -> dict[str, float]:
    """gain = LL sans - LL avec (×1000, positif : le groupe aide), e.t. bootstrap par journée."""
    v = tg[tg["season"].isin(seasons)]
    a, b = _per_match_loss(res_with, v, pre, mk), _per_match_loss(res_without, v, pre, mk)
    ok = (a.notna() & b.notna()).to_numpy()
    grp = matchday_groups(v.reset_index())[ok]
    a, b = a.to_numpy()[ok], b.to_numpy()[ok]
    return {"gain": 1000 * float(np.mean(b - a)), "se": 1000 * bootstrap_diff_se(b, a, grp), "n": int(ok.sum())}


# --------------------------------------------------------------------------- ablation (sélection 2223)
def ablation(m: pd.DataFrame) -> dict[str, Any]:
    data, groups = load_data(m)
    tg = _targets(m)
    allcols = [c for g in CANDIDATES for c in groups[g]]
    full = run_nomkt(data, allcols)
    _save("res_full.pkl", full)
    seasons = {"entrainement": sorted(data["season"].unique(), key=season_key), "selection": SELECT, "pseudo_test": PSEUDO}
    log_trial("ablation", {"modele": "sans_marche", "groupes": CANDIDATES, "retire": None, "critere": CRITERION, "info_clock": CLOCK},
              seasons, {"nomkt_1x2": {s: float(_per_match_loss(full, tg[tg["season"] == s], "nomkt_", ["1x2"]).mean()) for s in SELECT + PSEUDO}},
              version="v2")
    rows = []
    for g in CANDIDATES + ["tous"]:
        keep = [] if g == "tous" else [c for c in allcols if c not in set(groups[g])]
        res = run_nomkt(data, keep)
        r: dict[str, Any] = {"groupe": g}
        for name, ss in (("sel", SELECT), ("pseudo", PSEUDO)):
            r[f"nomkt_1x2_{name}"] = _gain(full, res, tg, ss, "nomkt_", ["1x2"])
            r[f"nomkt_3_{name}"] = _gain(full, res, tg, ss, "nomkt_", ["1x2", "ou25", "btts"])
            r[f"gbm_1x2_{name}"] = _gain(full, res, tg, ss, "gbm_", ["1x2"])
        s, p = r["nomkt_1x2_sel"], r["nomkt_1x2_pseudo"]
        r["garde"] = bool(s["gain"] > 2 * s["se"] and p["gain"] >= 0) if g != "tous" else None
        rows.append(r)
        log_trial("ablation", {"modele": "sans_marche", "retire": g, "critere": CRITERION, "regle": "gain sel > 2 e.t. et gain pseudo >= 0",
                               "info_clock": CLOCK}, seasons, {k: v for k, v in r.items() if k != "groupe"}, version="v2")
        log.info("Ablation sans marché %s", r)
    kept = [r["groupe"] for r in rows if r["garde"]]
    out = {"rows": rows, "kept": kept, "candidates": CANDIDATES}
    _save("ablation.json", out)
    return out


# --------------------------------------------------------------------------- absences (matchs couverts)
def _overlay_ll(base: np.ndarray, extra: np.ndarray | None, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Surcouche logistique multinomiale sur logits(base) [+ extra standardisé] : ajustée sur tr, LL par match sur te."""
    x = to_logits_multi(base)
    if extra is not None:
        mu, sd = np.nanmean(extra[tr], axis=0), np.nanstd(extra[tr], axis=0) + 1e-9
        e = np.where(np.isnan(extra), mu, extra)
        x = np.hstack([x, (e - mu) / sd])
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(x[tr], y[tr].astype(int))
    return logloss_rows(lr.predict_proba(x[te]), y[te])


def abs_diagnostic(m: pd.DataFrame) -> dict[str, Any]:
    from footpicks.features import build_features

    full = _load("res_full.pkl")
    base_m = m.set_index("match_id")
    ab = build_features(m, groups=["abs"])
    tg = _targets(m)
    cand = {
        "nomkt": full[["nomkt_p_h", "nomkt_p_d", "nomkt_p_a"]],
        "pinnacle_cloture": market_probs(base_m, closing=True)[["p_h", "p_d", "p_a"]],
        "pinnacle_ouverture": market_probs(base_m)[["p_h", "p_d", "p_a"]],
    }
    cov = ab.index[ab["abs_covered"] == 1]
    out: dict[str, Any] = {"couverture": {s: float(ab.loc[tg.index[tg["season"] == s].intersection(ab.index), "abs_covered"].mean())
                                          for s in ["2223", "2324", "2425"]}}
    for name, p in cand.items():
        v = tg.loc[tg.index.intersection(cov)]
        v = v[v["season"].isin(["2324", "2425"])]
        pp = p.reindex(v.index)
        v = v[pp.notna().all(axis=1)]
        b = p.reindex(v.index).to_numpy(float)
        y = v["y_1x2"].to_numpy(float)
        tr, te = (v["season"] == "2324").to_numpy(), (v["season"] == "2425").to_numpy()
        l0 = _overlay_ll(b, None, y, tr, te)
        l1 = _overlay_ll(b, ab.reindex(v.index)[ABS_COLS].to_numpy(float), y, tr, te)
        grp = matchday_groups(v[te].reset_index())
        r = {"n_train_2324": int(tr.sum()), "n_test_2425": int(te.sum()), "ll_sans_abs": float(l0.mean()), "ll_avec_abs": float(l1.mean()),
             "gain_x1000": 1000 * float(np.mean(l0 - l1)), "se_x1000": 1000 * bootstrap_diff_se(l0, l1, grp)}
        out[name] = r
        log_trial("ablation_couverte", {"groupe": "abs", "base": name, "surcouche": "logistique [logits base + abs]", "colonnes": ABS_COLS,
                                        "scenario": "releve_tardif (jour du match)"},
                  {"entrainement": ["2324"], "evaluation": ["2425"]}, r, version="v2",
                  note="diagnostic pseudo-test seulement : 0 % de couverture en 2223, aucune sélection possible")
        log.info("abs_ sur %s : %s", name, r)
    _save("abs.json", out)
    return out


# --------------------------------------------------------------------------- lectures finales
def _refs(m: pd.DataFrame) -> pd.DataFrame:
    b = m.set_index("match_id")
    avg = pd.DataFrame(devig(b[["avg_h", "avg_d", "avg_a"]].to_numpy(float)), index=b.index, columns=["p_h", "p_d", "p_a"])
    avg[["p_o25", "p_u25"]] = devig(b[["avg_o25", "avg_u25"]].to_numpy(float))
    return pd.concat([market_probs(b).add_prefix("pino_"), market_probs(b, closing=True).add_prefix("pinc_"), avg.add_prefix("avg_")], axis=1)


def readings(res: pd.DataFrame, m: pd.DataFrame, v11: pd.DataFrame | None) -> dict[str, Any]:
    allp = res.join(_refs(m))
    if v11 is not None:
        allp = allp.join(v11[[c for c in v11.columns if c.startswith("blend_")]].add_prefix("v11_"))
    tg = _targets(m)
    models = ["nomkt_", "gbm_", "mix_"] + (["v11_blend_"] if v11 is not None else [])
    refs = ["pino_", "pinc_", "avg_"]
    blocks = {f"saison_{s}": [s] for s in OOS}
    blocks.update({"validation_2223": SELECT, "pseudo_test_2324_2425": PSEUDO})
    out: dict[str, Any] = {}
    for name, ss in blocks.items():
        out[name] = {}
        for mk, col in (("1x2", "p_h"), ("ou25", "p_o25")):
            v = tg[tg["season"].isin(ss)]
            need = [p + col for p in models + refs]
            v = v[allp.reindex(v.index)[need].notna().all(axis=1)]
            if len(v) < 100:
                continue
            grp = matchday_groups(v.reset_index())
            ll = {p: _per_match_loss(allp, v, p, [mk]).to_numpy() for p in models + refs}
            r: dict[str, Any] = {"n": len(v), "ll": {p.rstrip("_"): float(ll[p].mean()) for p in ll}}
            for p in models:
                for q in refs:
                    r[f"{p.rstrip('_')}_moins_{q.rstrip('_')}_x1000"] = {"ecart": 1000 * float(np.mean(ll[p] - ll[q])),
                                                                         "se": 1000 * bootstrap_diff_se(ll[p], ll[q], grp)}
            out[name][mk] = r
    return out


def final(m: pd.DataFrame) -> dict[str, Any]:
    abl = _load("ablation.json")
    data, groups = load_data(m)
    kept = abl["kept"]
    v11p = ROOT / "data" / "models" / "v11" / "res_final.pkl"
    v11 = pd.read_pickle(v11p) if v11p.exists() else None
    full = _load("res_full.pkl")
    out = {"toutes_non_marche": readings(full, m, v11)}
    if sorted(kept) != sorted(CANDIDATES):
        sel = run_nomkt(data, [c for g in kept for c in groups[g]])
        _save("res_v2.pkl", sel)
        out["v2_selection"] = readings(sel, m, v11)
    out["n_essais"] = {"v2": count_trials(version="v2"), "selection_total": count_trials(["dc_grille", "variante", "ablation", "ablation_couverte"])}
    _save("metrics_final.json", out)
    for cfg, r in out.items():
        if cfg == "n_essais":
            continue
        log_trial("rapport", {"modele": cfg, "groupes": kept if cfg == "v2_selection" else CANDIDATES, "info_clock": CLOCK},
                  {"evaluation": OOS}, r, version="v2", note="lecture finale v2, configuration figée avant lecture ; aucun choix ; 2526 non lue")
    write_params(kept)
    return out


def write_params(kept: list[str]) -> None:
    """Ajoute / remplace la section v2 de params.yaml ; les clés v1 (premier niveau) restent intactes."""
    v1 = load_params()
    v2 = {
        "info_clock": CLOCK,
        "dc": dict(v1["dc"]),
        "gbm": {"per_league": False, "first_season": GBM_FIRST, "feature_groups": list(kept), "config": dict(GBM_CONFIG)},
        "nomkt": {"per_league": False, "C": 1.0, "sources": list(NOMKT_SOURCES)},
        "blend": {"per_league": False, "C": 1.0, "sources": list(MIX_SOURCES)},
    }
    text = PARAMS_PATH.read_text(encoding="utf-8")
    if V2_MARKER in text:
        text = text[: text.index(V2_MARKER)].rstrip("\n") + "\n"
    header = (
        f"\n{V2_MARKER}\n"
        "# v2 (étape 3) : GBM SANS MARCHÉ (aucune cote : ni mkt_ ni mktmove_), mélange sans marché DC + GBM (nomkt),\n"
        "# et mélange avec Pinnacle ouverture (repli moyenne du marché). Groupes : ablation sur 2223 seule\n"
        "# (gain 1X2 > 2 e.t. et pas de dégradation en pseudo-test 2324-2425). 2526 jamais lue.\n"
        "# abs_ (absences : date de publication inconnue, relevé tardif seulement, 0 % en 2223), lineup_ (0 % historique)\n"
        "# et xg_ (Understat : 0 %) : NON TESTABLES selon le protocole -> hors modèle. euro_ : pas de source.\n"
        f"# Candidats : {CANDIDATES} ; gardés : {kept}\n"
    )
    PARAMS_PATH.write_text(text + header + yaml.safe_dump({"v2": v2}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log.info("params.yaml : section v2 écrite (%s)", v2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ablation", "abs", "final", "all"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    m = load_dev_matches()
    if a.stage in ("ablation", "all"):
        ablation(m)
    if a.stage in ("abs", "all"):
        abs_diagnostic(m)
    if a.stage in ("final", "all"):
        final(m)


if __name__ == "__main__":
    main()
