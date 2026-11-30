"""Combinés : test de l'hypothèse d'indépendance entre deux jambes d'un même jour.

Un combiné est évalué avec p = p1 × p2. On compare, sur l'historique, la fréquence observée de
« deux jambes gagnantes » à la moyenne du produit des probas (modèle ; et marché Pinnacle sans
marge, mieux calibré, qui isole la dépendance du biais du modèle), avec un IC bootstrap par
journée (grappes = dates : les paires d'un même jour partagent des matchs). On donne aussi la
corrélation des résidus (w1 − q1, w2 − q2), nulle sous indépendance avec des probas justes.

Étude : ``python -m footpicks.backtest.combos`` — saisons de VALIDATION uniquement (2526 jamais
chargée), combinés que la v1 a proposés + large échantillon de paires de candidats. Chaque
évaluation est consignée dans docs/essais/configurations.jsonl. Aucun seuil n'est réglé ici.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest import engine
from footpicks.config import ROOT, load_config

log = logging.getLogger("footpicks.backtest.combos")

N_BOOT = 2000
OUT_JSON = ROOT / "data" / "backtest" / "independence_validation.json"


def independence_test(pairs: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0, prob_cols: tuple[str, str] = ("p1", "p2")) -> dict[str, Any]:
    """Test d'indépendance sur des paires de jambes.

    ``pairs`` : colonnes ``w1, w2`` (0/1), ``p1, p2`` (probas utilisées pour le produit) et
    ``cluster`` (unité de rééchantillonnage, la date). Renvoie n, fréquence observée des deux
    gagnantes, produit moyen attendu, ratio observé/attendu et différence avec IC95 bootstrap par
    grappe, corrélation des résidus avec IC95, p bilatérale (bootstrap, ratio = 1) et un verdict.
    """
    a, b = prob_cols
    w1, w2 = pairs["w1"].to_numpy(float), pairs["w2"].to_numpy(float)
    p1, p2 = pairs[a].to_numpy(float), pairs[b].to_numpy(float)
    ok = np.isfinite(w1) & np.isfinite(w2) & np.isfinite(p1) & np.isfinite(p2)
    w1, w2, p1, p2 = w1[ok], w2[ok], p1[ok], p2[ok]
    cl = pd.factorize(pairs["cluster"].to_numpy()[ok])[0]
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    both, exp = w1 * w2, p1 * p2
    r1, r2 = w1 - p1, w2 - p2
    G = int(cl.max()) + 1
    # sommes par grappe (le bootstrap tire des grappes avec remise)
    S = np.column_stack([np.bincount(cl, weights=x, minlength=G) for x in (both, exp, r1, r2, r1 * r2, r1 ** 2, r2 ** 2, np.ones(n))])

    def stats(T: np.ndarray) -> np.ndarray:
        sb, se, s1, s2, s12, s11, s22, nn = T
        m1, m2 = s1 / nn, s2 / nn
        cov = s12 / nn - m1 * m2
        v1, v2 = s11 / nn - m1 ** 2, s22 / nn - m2 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([sb / se, (sb - se) / nn, cov / np.sqrt(v1 * v2)])

    point = stats(S.sum(axis=0))
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = rng.integers(0, G, G)
        boots[i] = stats(S[idx].sum(axis=0))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    p_two = float(min(1.0, 2 * min((boots[:, 0] <= 1).mean(), (boots[:, 0] >= 1).mean())))
    rejected = bool(lo[0] > 1 or hi[0] < 1)
    return {
        "n": n, "n_clusters": G,
        "obs_both": float(both.mean()), "exp_both": float(exp.mean()),
        "ratio": float(point[0]), "ratio_lo": float(lo[0]), "ratio_hi": float(hi[0]),
        "diff": float(point[1]), "diff_lo": float(lo[1]), "diff_hi": float(hi[1]),
        "resid_corr": float(point[2]), "corr_lo": float(lo[2]), "corr_hi": float(hi[2]),
        "p_value": p_two, "rejected": rejected,
    }


def candidate_pairs(legs: pd.DataFrame, max_pairs: int = 200_000, seed: int = 0, same_match: bool = False) -> pd.DataFrame:
    """Paires de jambes d'une même date. ``legs`` : match_id, date, league, market, selection,
    p_model, p_ref, won. Matchs différents (comme un combiné) ; ``same_match=True`` : contrôle
    positif (deux issues du MÊME match, dépendance attendue). Échantillon aléatoire ≤ max_pairs."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in legs.groupby("date", sort=True) if len(g) >= 2]
    total = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    rate = min(1.0, 1.2 * max_pairs / max(total, 1))  # sous-échantillon uniforme (borne mémoire)
    out = []
    for g in groups:
        date = g["date"].iloc[0]
        i, j = np.triu_indices(len(g), k=1)
        mid = g["match_id"].to_numpy()
        keep = (mid[i] == mid[j]) if same_match else (mid[i] != mid[j])
        if rate < 1.0 and not same_match:
            keep &= rng.random(len(i)) < rate
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        A, B = g.iloc[i].reset_index(drop=True), g.iloc[j].reset_index(drop=True)
        out.append(pd.DataFrame({
            "cluster": date, "w1": A["won"].to_numpy(float), "w2": B["won"].to_numpy(float),
            "p1": A["p_model"].to_numpy(float), "p2": B["p_model"].to_numpy(float),
            "q1": A["p_ref"].to_numpy(float), "q2": B["p_ref"].to_numpy(float),
            "same_league": A["league"].to_numpy() == B["league"].to_numpy(),
            "same_market": A["market"].to_numpy() == B["market"].to_numpy(),
            "sel1": A["selection"].to_numpy(), "sel2": B["selection"].to_numpy(),
        }))
    if not out:
        return pd.DataFrame(columns=["cluster", "w1", "w2", "p1", "p2", "q1", "q2", "same_league", "same_market", "sel1", "sel2"])
    df = pd.concat(out, ignore_index=True)
    if len(df) > max_pairs:
        df = df.iloc[np.sort(rng.choice(len(df), max_pairs, replace=False))].reset_index(drop=True)
    return df


def stratified(pairs: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, Any]:
    """Test global et par strate (même championnat ou non × même type de marché ou non), avec
    probas du modèle (p) et du marché Pinnacle sans marge (q)."""
    res: dict[str, Any] = {}
    strata = {"toutes": np.ones(len(pairs), bool)}
    for sl in (True, False):
        for sm in (True, False):
            strata[f"{'meme' if sl else 'autre'}_champ|{'meme' if sm else 'autre'}_marche"] = (
                (pairs["same_league"] == sl) & (pairs["same_market"] == sm)).to_numpy()
    for k, msk in strata.items():
        sub = pairs[msk]
        res[k] = {"modele": independence_test(sub, n_boot, seed, ("p1", "p2")),
                  "marche": independence_test(sub, n_boot, seed, ("q1", "q2"))}
    return res


# --------------------------------------------------------------------------- étude sur la validation
def _legs(matches: pd.DataFrame, probs: pd.DataFrame, fr_margin: float, pin: dict, min_edge: float | None,
          prefix: str = "blend_", source: str = "fr_sim") -> pd.DataFrame:
    """Jambes candidates (modèle × source de cotes) avec issue et proba marché ; filtre d'edge optionnel."""
    c, s = engine.build_candidates(matches, probs, prefix, source, fr_margin)
    c = c.merge(s[["match_id", "selection", "won"]], on=["match_id", "selection"])
    c["p_ref"] = [pin[(a, b)] for a, b in zip(c["match_id"], c["selection"])]
    if min_edge is not None:
        c = c[c["p_model"] * c["odds"] - 1 > min_edge]
    return c.reset_index(drop=True)


def v1_combo_pairs(results: dict[str, Any], settle_won: dict, pin: dict, model_probs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Jambes des combinés réellement proposés par la v1 (variantes « règles »), paires dédupliquées ;
    p = proba du modèle de la variante qui l'a proposé."""
    rows, seen = [], set()
    for name, v in results["variants"].items():
        b = v["bets"]
        if b is None or not len(b) or "combine" not in set(b["kind"]):
            continue
        mp = model_probs[v["model"]]
        for r in b[b["kind"] == "combine"].itertuples(index=False):
            legs = [x.split("@")[0].rsplit(":", 1) for x in r.label.split(" + ")]
            key = tuple(sorted(tuple(lg) for lg in legs))
            if key in seen:
                continue
            seen.add(key)
            (m1, s1), (m2, s2) = legs
            rows.append({"cluster": r.date, "variant": name, "w1": settle_won[(m1, s1)], "w2": settle_won[(m2, s2)],
                         "p1": float(mp.loc[m1, s1]), "p2": float(mp.loc[m2, s2]),
                         "q1": pin.get((m1, s1), np.nan), "q2": pin.get((m2, s2), np.nan),
                         "same_league": m1.split("_")[0] == m2.split("_")[0],
                         "same_market": engine.MARKET_OF[s1] == engine.MARKET_OF[s2]})
    return pd.DataFrame(rows)


def run_study(n_boot: int = N_BOOT, max_pairs: int = 200_000, log_it: bool = True) -> dict[str, Any]:
    from footpicks.data import load_matches
    from footpicks.models.trials import log_trial

    cfg = load_config()
    seasons = list(cfg["seasons"]["validation"])
    assert not set(seasons) & set(cfg["seasons"]["holdout"]), "2526 interdite"
    m = load_matches(ROOT / cfg["paths"]["db"], leagues=cfg["leagues"], seasons=seasons)
    m["season"] = m["season"].astype(str)
    assert set(m["season"]) <= set(seasons)
    probs = pd.read_pickle(ROOT / "data" / "backtest" / "probs_validation.pkl")
    probs = probs.reindex(m["match_id"]).dropna(how="all")
    m = m[m["match_id"].isin(probs.index)].reset_index(drop=True)
    fr_margin, min_edge = float(cfg["backtest"]["fr_margin"]), float(cfg["picks"]["min_edge"])

    mi = m.set_index("match_id")
    won = engine.outcomes(mi)
    settle_won = {(k, s): won[i, j] for i, k in enumerate(mi.index) for j, s in enumerate(engine.SELECTIONS)}
    q = engine.reference_probs(mi, "fr_sim")[0]
    pin = {(k, s): q[i, j] for i, k in enumerate(mi.index) for j, s in enumerate(engine.SELECTIONS)}
    model_probs = {pre: pd.DataFrame(engine.model_sel_probs(probs.reindex(mi.index), pre), index=mi.index, columns=engine.SELECTIONS)
                   for pre in engine.MODEL_PREFIXES}

    out: dict[str, Any] = {"saisons": seasons, "n_boot": n_boot}
    with open(ROOT / "data" / "backtest" / "results_validation.pkl", "rb") as f:
        resv = pickle.load(f)
    v1 = v1_combo_pairs(resv, settle_won, pin, model_probs)
    out["v1_combines"] = {"n_distinct": int(len(v1)), "test": stratified(v1, n_boot) if len(v1) else {}}

    # Candidats d'edge > min_edge des 6 couples (modèle, source) des variantes v1 ; paires formées
    # à l'intérieur d'un même couple (un combiné vient d'une seule variante), puis regroupées.
    parts, n_legs = [], 0
    for k, (pre, src) in enumerate((pre, src) for pre in engine.MODEL_PREFIXES for src in ("fr_sim", "b365")):
        lg = _legs(m, probs, fr_margin, pin, min_edge, pre, src)
        n_legs += len(lg)
        parts.append(candidate_pairs(lg, max_pairs=max_pairs // 6, seed=k).assign(variant=f"{pre}|{src}"))
    pairs = pd.concat(parts, ignore_index=True)
    out["paires_candidats"] = {"source": "6 couples modèle × source, jambes d'edge > min_edge, même date, matchs différents",
                               "n_legs": int(n_legs), "test": stratified(pairs, n_boot)}
    # Toutes les jambes cotées (sans filtre d'edge) : échantillon le plus large, indépendant du modèle
    c_all = _legs(m, probs, fr_margin, pin, None)
    big = candidate_pairs(c_all, max_pairs=max_pairs, seed=1)
    # Contrôle positif : nul ET moins de 2,5 buts du MÊME match (dépendance connue : 0-0, 1-1).
    # (Toutes les paires croisées d'un match ne conviennent pas : leur somme est identique sous p et w.)
    same = candidate_pairs(c_all[c_all["selection"].isin(["D", "U2.5"])], max_pairs=max_pairs, same_match=True)
    out["controle_meme_match"] = {"n": int(len(same)), "test": {"toutes": {
        "modele": independence_test(same, n_boot, 0, ("p1", "p2")), "marche": independence_test(same, n_boot, 0, ("q1", "q2"))}}}
    out["paires_toutes_cotes"] = {"n_legs": int(len(c_all)), "test": stratified(big, n_boot)}

    out["par_variante"] = {k: independence_test(g, n_boot, 0, ("p1", "p2")) for k, g in pairs.groupby("variant")}
    dep = out["paires_candidats"]["test"]["toutes"]["marche"]   # dépendance entre matchs (probas calibrées)
    mod = out["paires_candidats"]["test"]["toutes"]["modele"]   # ce que suppose le combiné (produit des p modèle)
    out["verdict"] = {"dependance_rejetee": bool(dep["rejected"]), "dependance_ratio": round(dep["ratio"], 4),
                      "dependance_ic95": [round(dep["ratio_lo"], 4), round(dep["ratio_hi"], 4)],
                      "product_rejected": bool(mod["rejected"]), "joint_ratio": round(mod["ratio"], 4),
                      "joint_ic95": [round(mod["ratio_lo"], 4), round(mod["ratio_hi"], 4)]}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if log_it:
        def short(t: dict) -> dict:
            return {k: {src: {x: t[k][src].get(x) for x in ("n", "obs_both", "exp_both", "ratio", "ratio_lo", "ratio_hi", "resid_corr", "corr_lo", "corr_hi", "p_value")}
                        for src in t[k]} for k in t}
        log_trial("independance_combines", {"test": "obs(2 jambes gagnantes) vs moyenne(p1 p2), bootstrap par date", "n_boot": n_boot,
                                           "paires": "même date, matchs différents", "max_pairs": max_pairs},
                  {"evaluation": seasons},
                  {"v1_combines": short(out["v1_combines"]["test"]) if len(v1) else {}, "paires_candidats": short(out["paires_candidats"]["test"]),
                   "paires_toutes_cotes": short(out["paires_toutes_cotes"]["test"]), "controle_meme_match": short(out["controle_meme_match"]["test"]),
                   "par_variante": {k: {x: v.get(x) for x in ("n", "ratio", "ratio_lo", "ratio_hi")} for k, v in out["par_variante"].items()},
                   "verdict": out["verdict"]},
                  version="v2", note="diagnostic de l'hypothèse d'indépendance des combinés ; aucun seuil réglé")
    return out


OUT_JSON_V2 = ROOT / "data" / "backtest" / "independence_v2.json"


def run_study_v2(n_boot: int = N_BOOT, max_pairs: int = 200_000, log_it: bool = True) -> dict[str, Any]:
    """Objection 19 : ``joint_ratio`` ré-estimé sur le modèle UTILISÉ (mélange v2, ``probs_v2_dev.pkl``),
    validation 2223 + pseudo-test 2324-2425 uniquement (2526 jamais chargée), paires du MÊME RELEVÉ
    (``info_cutoff`` : un combiné v2 se décide par relevé), grappes = relevés. Jambes : candidats d'edge
    > min_edge (cote FR simulée et Bet365), comme l'étude v1. Aucun seuil réglé ; les combinés restent
    désactivés par défaut."""
    from footpicks.clock import info_cutoff_of_dates
    from footpicks.data import load_matches
    from footpicks.models.trials import log_trial

    cfg = load_config()
    seasons = list(cfg["seasons"]["validation"])
    assert not set(seasons) & set(cfg["seasons"]["holdout"]), "2526 interdite"
    m = load_matches(ROOT / cfg["paths"]["db"], leagues=cfg["leagues"], seasons=seasons)
    m["season"] = m["season"].astype(str)
    assert set(m["season"]) <= set(seasons)
    probs = pd.read_pickle(ROOT / "data" / "backtest" / "v2" / "probs_v2_dev.pkl")
    probs = probs.reindex(m["match_id"]).dropna(how="all")
    m = m[m["match_id"].isin(probs.index)].reset_index(drop=True)
    fr_margin, min_edge = float(cfg["backtest"]["fr_margin"]), float(cfg["picks"]["min_edge"])
    mi = m.set_index("match_id")
    q = engine.reference_probs(mi, "fr_sim")[0]
    pin = {(k, sel): q[i, j] for i, k in enumerate(mi.index) for j, sel in enumerate(engine.SELECTIONS)}
    out: dict[str, Any] = {"saisons": seasons, "modele": "mélange v2 (blend_, probs_v2_dev.pkl)", "paires": "même relevé (info_cutoff), matchs différents",
                           "n_boot": n_boot}
    parts = []
    for k, src in enumerate(("fr_sim", "b365")):
        lg = _legs(m, probs, fr_margin, pin, min_edge, "blend_", src)
        lg["date"] = pd.Series(info_cutoff_of_dates(lg["date"])).astype(str).to_numpy()  # regroupement par relevé
        parts.append(candidate_pairs(lg, max_pairs=max_pairs // 2, seed=k).assign(variant=f"blend_v2|{src}", n_legs=len(lg)))
    pairs = pd.concat(parts, ignore_index=True)
    out["par_source"] = {k: independence_test(g, n_boot, 0, ("p1", "p2")) for k, g in pairs.groupby("variant")}
    out["test"] = stratified(pairs, n_boot)
    mod, dep = out["test"]["toutes"]["modele"], out["test"]["toutes"]["marche"]
    out["verdict"] = {"product_rejected": bool(mod["rejected"]), "joint_ratio": round(mod["ratio"], 4),
                      "joint_ic95": [round(mod["ratio_lo"], 4), round(mod["ratio_hi"], 4)],
                      "dependance_rejetee": bool(dep["rejected"]), "dependance_ratio": round(dep["ratio"], 4),
                      "dependance_ic95": [round(dep["ratio_lo"], 4), round(dep["ratio_hi"], 4)], "n_paires": int(mod["n"])}
    OUT_JSON_V2.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if log_it:
        log_trial("independance_combines", {"test": "obs(2 jambes gagnantes) vs moyenne(p1 p2), bootstrap par relevé", "n_boot": n_boot,
                                           "modele": "mélange v2", "paires": out["paires"], "max_pairs": max_pairs},
                  {"evaluation": seasons},
                  {"par_source": {k: {x: v.get(x) for x in ("n", "ratio", "ratio_lo", "ratio_hi")} for k, v in out["par_source"].items()},
                   "verdict": out["verdict"]},
                  version="v2", note="objection 19 : joint_ratio ré-estimé sur le mélange v2 (validation 2223 + pseudo-test), "
                                     "paires du même relevé ; aucun seuil réglé, combinés toujours désactivés")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test d'indépendance des combinés (validation, jamais 2526).")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--max-pairs", type=int, default=200_000)
    ap.add_argument("--v2", action="store_true", help="objection 19 : ratio du mélange v2, paires du même relevé")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.v2:
        o = run_study_v2(args.n_boot, args.max_pairs)
        for k, r in o["par_source"].items():
            print(f"  {k:<16} modèle n={r['n']:>6} ratio={r['ratio']:.3f} [{r['ratio_lo']:.3f};{r['ratio_hi']:.3f}]")
        print("verdict :", o["verdict"])
        return 0
    out = run_study(args.n_boot, args.max_pairs)
    for k in ("v1_combines", "paires_candidats", "paires_toutes_cotes", "controle_meme_match"):
        t = out[k]["test"].get("toutes", {})
        for src, r in t.items():
            if r.get("n"):
                print(f"{k:<22} {src:<7} n={r['n']:>7} obs={r['obs_both']:.4f} att={r['exp_both']:.4f} ratio={r['ratio']:.3f} "
                      f"[{r['ratio_lo']:.3f};{r['ratio_hi']:.3f}] corr={r['resid_corr']:+.4f} [{r['corr_lo']:+.4f};{r['corr_hi']:+.4f}] p={r['p_value']:.3f}")
    for k, r in out["par_variante"].items():
        print(f"  {k:<14} modèle n={r['n']:>6} ratio={r['ratio']:.3f} [{r['ratio_lo']:.3f};{r['ratio_hi']:.3f}]")
    print("verdict :", out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
