"""Backtest v2 : comparaison v1 / v2 sur les MÊMES matchs, avec les règles strictes v2 de config.yaml.

``PYTHONPATH=src python -m footpicks.backtest.v2 {probs,run,report,all}``

* probas : ``predict_walk_forward(version="v1")`` (mélange v1.1) et ``version="v2"`` (mélange v2
  ``blend_`` et modèle sans marché ``nomkt_``), une fois pour 2223-2425 (2526 non chargée), une fois
  pour 2526 (GRILLÉE : déjà ouverte en v1, n'est plus un test indépendant) ; cache ``data/backtest/v2/``.
* mêmes règles pour tous (config.yaml : combinés désactivés, filtre CLV, décisions par relevé, cote ≥ 1,50,
  0 à 2 propositions par relevé, Kelly 1/4, 2 € / 4 €, STOP à 50 €), mêmes sources de cotes
  (FR simulée, Bet365 réelle, repli moyenne). Aucun paramètre n'est réglé ici.
* variante pré-enregistrée « combinés activés + correction joint_ratio » (``picks.combos.enabled = true``,
  bloc ``independence`` de config.yaml inchangé).
* diagnostic absences (``abs_``, relevé tardif = jour du match, cotes de clôture) sur les matchs couverts de 2425.
L'outil ne place jamais de pari : il simule des PROPOSITIONS.
"""
from __future__ import annotations

import argparse
import copy
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from footpicks.backtest import engine, metrics
from footpicks.config import ROOT, load_config

log = logging.getLogger("footpicks.backtest.v2")

OUT_DIR = ROOT / "data" / "backtest" / "v2"
REPORT_HTML = ROOT / "docs" / "backtest_v2.html"
GRILLEE = "GRILLÉE : déjà ouverte en v1, n'est plus un test indépendant"
DEV_SEASONS = ["2223", "2324", "2425"]
BURNT_SEASONS = ["2526"]

# (clé, libellé, saisons, date min incluse, date max exclue, étiquette, testée dans Holm)
PERIODS: list[tuple[str, str, list[str], str | None, str | None, str, bool]] = [
    ("validation", "Validation 2223", ["2223"], None, None, "sélection v2 faite sur cette saison : optimiste", True),
    ("pseudo", "Pseudo-test 2324-2425", ["2324", "2425"], None, None, "pseudo-test (déjà vu en v1 pour le choix du modèle)", True),
    ("2526", "2526 complète", ["2526"], None, None, GRILLEE, True),
    ("2526_ad", "2526 août-déc 2025", ["2526"], None, "2026-01-01", GRILLEE, False),
    ("2526_jm", "2526 janv-mai 2026", ["2526"], "2026-01-01", None, GRILLEE, False),
]
# modèles comparés : (clé, version de predict_walk_forward, préfixe d'origine)
MODELS: list[tuple[str, str, str]] = [("v1_blend", "v1", "blend_"), ("v2_blend", "v2", "blend_"), ("v2_nomkt", "v2", "nomkt_")]
MODEL_FR = {"v1_blend": "Mélange v1", "v2_blend": "Mélange v2", "v2_nomkt": "Sans marché v2", "sans_abs": "Mélange v2 + surcouche sans abs_",
            "avec_abs": "Mélange v2 + surcouche avec abs_"}
SOURCES = ("fr_sim", "b365", "fr_avg")
SOURCE_FR = {"fr_sim": "FR simulée (Pinnacle + 6,5 %)", "b365": "Bet365 réelle", "fr_avg": "Repli moyenne (avg + 6,5 %)"}
ABS_COLS = ["abs_home_missing", "abs_away_missing", "abs_home_new", "abs_away_new", "abs_home_susp", "abs_away_susp"]


def prefix_of(model_key: str) -> str:
    return model_key.replace("_", "") + "_"  # v1_blend -> v1blend_


def vname(model: str, source: str, combos: bool) -> str:
    return f"{model}|{source}|{'combines' if combos else 'simples'}"


def combo_config(config: dict[str, Any]) -> dict[str, Any]:
    """Variante pré-enregistrée : combinés activés, correction joint_ratio de config.yaml inchangée."""
    c = copy.deepcopy(config)
    c["picks"]["combos"]["enabled"] = True
    return c


# --------------------------------------------------------------------------- données / probas
def load_all(config: dict[str, Any], with_burnt: bool) -> pd.DataFrame:
    from footpicks.data import load_matches

    s = config["seasons"]
    seasons = list(s["warmup"]) + list(s["tuning"]) + list(s["validation"]) + (list(s["holdout"]) if with_burnt else [])
    m = load_matches(ROOT / config["paths"]["db"], leagues=config["leagues"], seasons=seasons)
    m["season"] = m["season"].astype(str)
    if not with_burnt:
        assert not set(m["season"]) & set(BURNT_SEASONS)
    return m


def compute_probs(config: dict[str, Any], out_dir: Path = OUT_DIR, force: bool = False) -> pd.DataFrame:
    """Probas v1 et v2 (4 appels séquentiels à predict_walk_forward, jamais en parallèle), en cache."""
    from footpicks.models import predict_walk_forward

    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for tag, seasons, burnt in (("dev", DEV_SEASONS, False), ("2526", BURNT_SEASONS, True)):
        m = None
        per_version = {}
        for version in ("v1", "v2"):
            f = out_dir / f"probs_{version}_{tag}.pkl"
            if f.exists() and not force:
                per_version[version] = pd.read_pickle(f)
                continue
            if m is None:
                m = load_all(config, with_burnt=burnt)
            log.info("predict_walk_forward(version=%s, saisons=%s)", version, seasons)
            p = predict_walk_forward(m, seasons, version=version)
            p.to_pickle(f)
            per_version[version] = p
        frames.append(merge_versions(per_version["v1"], per_version["v2"]))
    return pd.concat(frames)


def merge_versions(p1: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    """Une table, préfixes v1blend_ / v2blend_ / v2nomkt_ / v2dc_ / v2gbm_, restreinte aux MÊMES match_id
    (ceux où les deux versions ont des probas 1X2 et O/U complètes)."""
    parts = {"v1blend_": (p1, "blend_"), "v2blend_": (p2, "blend_"), "v2nomkt_": (p2, "nomkt_"), "v2dc_": (p2, "dc_"), "v2gbm_": (p2, "gbm_")}
    cols = ["p_h", "p_d", "p_a", "p_o25", "p_u25", "p_btts_y", "p_btts_n"]
    out = pd.concat([df[[src + c for c in cols]].rename(columns=lambda c, s=src, n=new: n + c[len(s):]) for new, (df, src) in parts.items()], axis=1)
    key = [f"{p}{c}" for p in ("v1blend_", "v2blend_", "v2nomkt_") for c in cols[:5]]
    ok = out[key].notna().all(axis=1)
    if (~ok).any():
        log.warning("%d matchs sans probas complètes pour les deux versions : exclus", int((~ok).sum()))
    return out[ok]


# --------------------------------------------------------------------------- simulation
def period_matches(m: pd.DataFrame, probs: pd.DataFrame, seasons: list[str], lo: str | None, hi: str | None) -> pd.DataFrame:
    d = m["date"].astype(str)
    sel = m["season"].astype(str).isin(seasons) & m["match_id"].isin(probs.index)
    if lo:
        sel &= d >= lo
    if hi:
        sel &= d < hi
    return m[sel].copy()


def implied_ev(bets: pd.DataFrame) -> float:
    """Espérance implicite par € misé = Σ mise × (exp(CLV) − 1) / Σ mise (cote prise contre la clôture
    équitable) : l'estimateur principal, bien moins bruité que le ROI."""
    if bets.empty:
        return float("nan")
    b = bets[np.isfinite(bets["clv"].astype(float))]
    if b.empty or b["stake"].sum() <= 0:
        return float("nan")
    return float((b["stake"] * (np.exp(b["clv"].astype(float)) - 1)).sum() / b["stake"].sum())


def run_variant(m: pd.DataFrame, probs: pd.DataFrame, prefix: str, source: str, config: dict[str, Any], n_boot: int,
                group_by: str | None = None) -> dict[str, Any]:
    fr_margin = float(config["backtest"]["fr_margin"])
    init = float(config["bankroll"]["initial"])
    cands, settle = engine.build_candidates(m, probs, prefix, source, fr_margin, metrics.devig_method(config))
    bets, journal, equity = engine.simulate_rules(cands, settle, config, group_by=group_by)
    met = metrics.bet_metrics(bets, equity, init, n_boot=n_boot)
    met["implied_ev"] = implied_ev(bets)
    met["implied_ev_prop"] = implied_ev(bets.assign(clv=bets["clv_prop"])) if "clv_prop" in bets.columns else float("nan")
    met["n_decisions"] = len(journal)
    met["n_bettable_matches"] = int(cands["match_id"].nunique())
    met["n_clv_rejected"] = int(journal["n_clv_rejected"].sum()) if len(journal) else 0
    met["stopped"] = bool((journal["option"] == "STOP").any()) if len(journal) else False
    return {"metrics": met, "bets": bets, "equity": equity, "by_league": metrics.breakdown(bets, "league"),
            "by_market": metrics.breakdown(bets, "market"), "by_kind": metrics.breakdown(bets, "kind")}


def prob_quality(m: pd.DataFrame, probs: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    pm = metrics.prob_metrics(m, probs.reindex(m["match_id"]), prefixes)
    return pm[pm["sample"] == "commun"].reset_index(drop=True)


def run_period(key: str, m_all: pd.DataFrame, probs: pd.DataFrame, config: dict[str, Any], n_boot: int) -> dict[str, Any]:
    _, label, seasons, lo, hi, tag, tested = next(p for p in PERIODS if p[0] == key)
    m = period_matches(m_all, probs, seasons, lo, hi)
    res: dict[str, Any] = {"key": key, "label": label, "tag": tag, "seasons": seasons, "tested": tested, "n_matches": len(m),
                           "match_ids": sorted(m["match_id"]), "variants": {}}
    res["pinnacle_open_1x2"] = int(m[["ps_h", "ps_d", "ps_a"]].notna().all(axis=1).sum())
    res["prob"] = prob_quality(m, probs, ("v1blend_", "v2blend_", "v2nomkt_"))
    cfg_c = combo_config(config)
    for model, _, _ in MODELS:
        for source in SOURCES:
            for combos in (False, True):
                v = run_variant(m, probs, prefix_of(model), source, cfg_c if combos else config, n_boot)
                v.update({"model": model, "source": source, "combos": combos, "match_ids": res["match_ids"]})
                res["variants"][vname(model, source, combos)] = v
                mt = v["metrics"]
                log.info("%s %s : %d propositions, ROI %s, CLV %s", key, vname(model, source, combos), mt["n"],
                         f"{mt['roi']:.3f}" if mt["n"] else "—", f"{mt['clv_mean']:.4f}" if mt["n"] else "—")
    return res


# --------------------------------------------------------------------------- absences (relevé tardif)
LATE_SWAP = {"ps_h": "psc_h", "ps_d": "psc_d", "ps_a": "psc_a", "p_o25": "pc_o25", "p_u25": "pc_u25",
             "b365_h": "b365c_h", "b365_d": "b365c_d", "b365_a": "b365c_a", "b365_o25": "b365c_o25", "b365_u25": "b365c_u25",
             "avg_h": "avgc_h", "avg_d": "avgc_d", "avg_a": "avgc_a", "avg_o25": "avgc_o25", "avg_u25": "avgc_u25"}


def late_odds(m: pd.DataFrame) -> pd.DataFrame:
    """Relevé tardif (jour du match) : les cotes disponibles sont celles de CLÔTURE. Les colonnes
    d'ouverture sont remplacées par la clôture (FR simulée = Pinnacle clôture + 6,5 %, Bet365 clôture,
    moyenne de clôture) ; la CLV y est donc nulle hors marge, par construction."""
    out = m.copy()
    for o, c in LATE_SWAP.items():
        out[o] = m[c]
    return out


def abs_overlay_probs(m_dev: pd.DataFrame, probs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index]:
    """Surcouche logistique multinomiale sur les logits 1X2 du mélange v2, ajustée sur les matchs couverts de
    2324, appliquée aux matchs couverts de 2425 : sans abs_ / avec abs_ (mêmes matchs, même procédure que
    tuning_v2.abs_diagnostic). O/U inchangé (abs_ n'est pas utilisé pour l'O/U)."""
    from sklearn.linear_model import LogisticRegression

    from footpicks.features import build_features
    from footpicks.models.common import to_logits_multi

    ab = build_features(m_dev, groups=["abs"])
    meta = m_dev.set_index("match_id")
    cov = ab.index[(ab["abs_covered"] == 1) & ab.index.isin(probs.index)]
    v = meta.loc[cov]
    v = v[v["season"].isin(["2324", "2425"]) & v["ftr"].isin(["H", "D", "A"])]
    y = v["ftr"].map({"H": 0, "D": 1, "A": 2}).to_numpy(int)
    tr, te = (v["season"] == "2324").to_numpy(), (v["season"] == "2425").to_numpy()
    base = probs.loc[v.index, ["v2blend_p_h", "v2blend_p_d", "v2blend_p_a"]].to_numpy(float)
    x0 = to_logits_multi(base)
    extra = ab.loc[v.index, ABS_COLS].to_numpy(float)
    mu, sd = np.nanmean(extra[tr], axis=0), np.nanstd(extra[tr], axis=0) + 1e-9
    x1 = np.hstack([x0, (np.where(np.isnan(extra), mu, extra) - mu) / sd])
    outs = []
    for x, pre in ((x0, "sansabs_"), (x1, "avecabs_")):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(x[tr], y[tr])
        p = lr.predict_proba(x[te])
        df = pd.DataFrame(index=v.index[te])
        df[pre + "p_h"], df[pre + "p_d"], df[pre + "p_a"] = p[:, 0], p[:, 1], p[:, 2]
        for c in ("p_o25", "p_u25", "p_btts_y", "p_btts_n"):
            df[pre + c] = probs.loc[df.index, "v2blend_" + c].to_numpy()
        outs.append(df)
    cover = {s: float(ab.reindex(meta.index[meta["season"] == s])["abs_covered"].eq(1).mean()) for s in DEV_SEASONS}
    return pd.concat(outs, axis=1), pd.DataFrame({"couverture": cover}), v.index[te]


def run_abs(m_dev: pd.DataFrame, probs: pd.DataFrame, config: dict[str, Any], n_boot: int) -> dict[str, Any]:
    ov, cover, ids = abs_overlay_probs(m_dev, probs)
    m = m_dev[m_dev["match_id"].isin(ids)].copy()
    allp = pd.concat([ov, probs.loc[ids, [c for c in probs.columns if c.startswith("v2blend_")]]], axis=1)
    res: dict[str, Any] = {"key": "abs_2425", "label": "Absences : matchs couverts de 2425 (relevé tardif)", "n_matches": len(m),
                           "match_ids": sorted(ids), "coverage": cover["couverture"].to_dict(), "variants": {}, "tested": True,
                           "tag": "diagnostic : abs_ non retenu par la v2 (ablation négative) ; surcouche ajustée sur 2324"}
    res["prob"] = prob_quality(m, allp, ("sansabs_", "avecabs_", "v2blend_"))
    res["prob_late"] = prob_quality(late_odds(m), allp, ("sansabs_", "avecabs_"))  # « Pinnacle ouverture » = clôture ici
    ml = late_odds(m)
    for model in ("sans_abs", "avec_abs"):
        for source in SOURCES:
            v = run_variant(ml, allp, model.replace("_", "") + "_", source, config, n_boot, group_by="date")
            v.update({"model": model, "source": source, "combos": False})
            res["variants"][vname(model, source, False)] = v
    return res


# --------------------------------------------------------------------------- tests multiples, journal
def bets_signature(bets: pd.DataFrame) -> tuple:
    """Signature d'une suite de paris (relevé, libellé, mise, gain) : deux variantes de même signature
    sont le MÊME test (ex. « combinés activés » sans aucun combiné proposé = simples)."""
    if bets is None or not len(bets):
        return ()
    return tuple(zip(bets["date"].astype(str), bets["label"].astype(str), bets["stake"].round(4), bets["profit"].round(4)))


def apply_holm(results: dict[str, Any]) -> int:
    """Holm sur les variantes v2 DISTINCTES des périodes testées (validation, pseudo-test, 2526 complète,
    diagnostic absences) ; les sous-périodes de 2526 ne sont pas des tests supplémentaires.

    Objection 24 : les doublons (même suite de paris dans la même période, typiquement « combinés
    activés » sans combiné proposé, ou deux variantes sans aucun pari) sont retirés AVANT la correction ;
    chaque doublon reçoit la p de Holm de son représentant. ``results["n_holm_raw"]`` garde le nombre
    de variantes avant dédoublonnage. Renvoie le nombre de variantes distinctes."""
    pv: dict[str, float] = {}
    rep_of: dict[str, str] = {}
    seen: dict[tuple, str] = {}
    n_raw = 0
    for pk, r in results["periods"].items():
        if not r["tested"]:
            continue
        for vk, v in r["variants"].items():
            if v["model"] == "v1_blend":
                continue
            n_raw += 1
            key = f"{pk}::{vk}"
            sig = (pk, bets_signature(v["bets"]))
            if sig in seen:
                rep_of[key] = seen[sig]
                continue
            seen[sig] = key
            rep_of[key] = key
            pv[key] = v["metrics"]["p_value"]
    adj = metrics.holm(pv)
    for key, rep in rep_of.items():
        pk, vk = key.split("::")
        mt = results["periods"][pk]["variants"][vk]["metrics"]
        mt["p_holm"] = adj[rep]
        mt["holm_duplicate_of"] = None if rep == key else rep
    results["n_holm_raw"] = n_raw
    return len(pv)


def journal_trial(r: dict[str, Any], config: dict[str, Any]) -> None:
    from footpicks.models.trials import log_trial

    regles = {"combos": "désactivés (variante « combinés activés + joint_ratio » rapportée à part)",
              "clv_filter": config["picks"]["clv_filter"], "group_by": config["backtest"].get("group_by"), "min_odds": config["picks"]["min_odds"],
              "max_per_day": config["picks"]["max_per_day"], "kelly": config["bankroll"]["kelly_fraction"],
              "mises": [config["bankroll"]["max_stake_pct"] * config["bankroll"]["initial"], config["bankroll"]["max_daily_stake"]],
              "stop": config["bankroll"]["stop_loss_level"]}
    met = {k: {"n": v["metrics"]["n"], "roi": v["metrics"]["roi"], "clv": v["metrics"]["clv_mean"], "p": v["metrics"]["p_value"]}
           for k, v in r["variants"].items()}
    burnt = any(s in BURNT_SEASONS for s in r.get("seasons", []))
    log_trial("holdout" if burnt else "backtest_v2",
              {"lecture": f"backtest v2 : {r['label']}", "modeles": sorted({v['model'] for v in r["variants"].values()}),
               "sources": list(SOURCES), "regles": regles},
              {"evaluation": r.get("seasons", ["2425"])}, {"n_matchs": r["n_matches"], "variantes": met}, version="v2",
              note=((GRILLEE + " ; lecture backtest v2, aucun réglage") if burnt else "aucun paramètre réglé ; règles de config.yaml")
              + f" ; recalcul après audit phase 3 : dévigoration de mesure {metrics.devig_method(config)} (objections 15-16), "
                "Holm sans doublons (objection 24)")


# --------------------------------------------------------------------------- résumé
def _p(x: Any, d: int = 1) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{100 * v:+.{d}f}%"


def verdict(results: dict[str, Any], min_clv: float = 0.01) -> str:
    """Verdict en une phrase, dérivé des chiffres du pseudo-test (pas écrit à la main)."""
    ps = results["periods"]["pseudo"]
    vs = [(MODEL_FR[v["model"]], v["metrics"]) for v in ps["variants"].values()
          if v["model"] != "v1_blend" and v["source"] == "b365" and not v["combos"] and v["metrics"]["n"]]
    sig = results["n_significant"]
    clvs = ", ".join(f"{k} {100 * m['clv_mean']:+.1f} %" for k, m in vs)
    fo = ps.get("filter_only", {}).get("clv_filter", float("nan"))
    beats = sig > 0 or any(m["clv_mean"] > min_clv and m.get("clv_lo", -1) > 0 and m["clv_mean"] > fo for _, m in vs)
    ref = f", sans dépasser le filtre CLV seul sans modèle ({100 * fo:+.1f} %)" if np.isfinite(fo) else ""
    if not beats:
        return (f"La v2 ne bat pas le marché : 0 variante v2 significative après Holm sur {results['n_holm']}, et en pseudo-test la CLV des "
                f"propositions Bet365 v2 ({clvs}) reste sous le seuil de +{100 * min_clv:.0f} % avec un IC95 qui contient 0{ref}.")
    return f"Signal à confirmer en direct : {sig} variante(s) v2 significative(s) après Holm ; CLV pseudo-test {clvs}."


def summary_text(results: dict[str, Any]) -> str:
    L = ["=== foot-picks BACKTEST v2 — v1 contre v2, mêmes matchs, mêmes règles (aucun pari placé) ; CLV dévigorée « power » (pw), proportionnelle (prop) en sensibilité ===",
         "VERDICT : " + verdict(results), "ARGENT RÉEL : NON (go/no-go en direct non rempli : 0 proposition en direct)"]
    for pk in ("validation", "pseudo", "2526"):
        r = results["periods"][pk]
        pr = r["prob"]
        ll = {s: x for s, x in zip(pr[pr["market"] == "1x2"]["source"], pr[pr["market"] == "1x2"]["logloss"])}
        L.append(f"[{r['label']}{' — GRILLÉE' if 'GRILL' in r['tag'] else ''}] {r['n_matches']} matchs ; LL 1X2 (n={int(pr[pr['market']=='1x2']['n'].iloc[0])}) "
                 + " ".join(f"{k.replace('blend_', 'M').replace('nomkt_', 'SM').replace('Pinnacle ', 'Pin.')}={v:.4f}" for k, v in ll.items()))
        for model in ("v1_blend", "v2_blend", "v2_nomkt"):
            v = r["variants"][vname(model, "b365", False)]["metrics"]
            f = r["variants"][vname(model, "fr_sim", False)]["metrics"]
            L.append(f"  {MODEL_FR[model]:<15} Bet365 n={v['n']:>3} ROI {_p(v['roi'])} [{_p(v['ci_lo'], 0)};{_p(v['ci_hi'], 0)}] "
                     f"CLV pw {_p(v['clv_mean'])} [{_p(v.get('clv_lo'))};{_p(v.get('clv_hi'))}] prop {_p(v.get('clv_prop_mean'))} "
                     f"cote {v['mean_odds'] if v['n'] else float('nan'):.1f} bk {v['final_bankroll']:.1f}€ | FR sim n={f['n']}")
    for pk in ("2526_ad", "2526_jm"):
        r = results["periods"][pk]
        v1 = r["variants"][vname("v1_blend", "b365", False)]["metrics"]
        v2 = r["variants"][vname("v2_blend", "b365", False)]["metrics"]
        L.append(f"  {r['label']} (GRILLÉE) Bet365 : v1 n={v1['n']} ROI {_p(v1['roi'])} | v2 n={v2['n']} ROI {_p(v2['roi'])} CLV {_p(v2['clv_mean'], 2)}")
    a = results["periods"].get("abs_2425")
    if a is not None:
        pr = a["prob"][a["prob"]["market"] == "1x2"]
        ll = dict(zip(pr["source"], pr["logloss"]))
        vs, va = a["variants"][vname("sans_abs", "b365", False)]["metrics"], a["variants"][vname("avec_abs", "b365", False)]["metrics"]
        L.append(f"Absences (2425 couverts, {a['n_matches']} matchs, relevé tardif) : LL sans {ll.get('sansabs_', np.nan):.4f} / avec {ll.get('avecabs_', np.nan):.4f} ; "
                 f"Bet365 clôture n={vs['n']}/{va['n']} ROI {_p(vs['roi'])}/{_p(va['roi'])} — échantillon de paris minuscule")
    fo = [(results["periods"][k]["label"].split(" ")[0], results["periods"][k].get("filter_only")) for k in ("validation", "pseudo", "2526")]
    if all(x for _, x in fo):
        L.append("SANS modèle (Bet365, cote ≥ 1,50), filtre CLV seul, power : " + ", ".join(f"{k} {_p(x['clv_filter'])} (n={x['n_filter']})" for k, x in fo)
                 + " ; toutes sélections : " + ", ".join(f"{_p(x['clv_all'])}" for _, x in fo))
        L.append("  idem en proportionnelle (avant audit, ARTEFACT) : " + ", ".join(f"{k} {_p(x.get('clv_filter_prop'))} (n={x.get('n_filter_prop')})" for k, x in fo))
    nc = sum(v["metrics"]["n_combine"] for r in results["periods"].values() for v in r["variants"].values() if v["combos"])
    jr = results["config_picks"]["combos"]["independence"]["joint_ratio"]
    L.append(f"Variante « combinés activés + joint_ratio » (×{jr}) : {nc} combiné proposé au total (aucune paire de jambes ne passe le filtre CLV)")
    L.append(f"Tests multiples : {results['n_holm']} variantes v2 distinctes (Holm ; {results.get('n_holm_raw', results['n_holm'])} avant dédoublonnage) ; significatives : {results['n_significant']} ; "
             f"essais journalisés au total : {results['n_trials']} (sélection : {results['n_trials_selection']})")
    L.append("Rapport : docs/backtest_v2.html")
    assert len(L) < 30
    return "\n".join(L)


# --------------------------------------------------------------------------- main
def run_all(config: dict[str, Any], probs: pd.DataFrame, n_boot: int = metrics.N_BOOT, journal: bool = True,
            matches: tuple[pd.DataFrame, pd.DataFrame] | None = None, with_abs: bool = True) -> dict[str, Any]:
    from footpicks.models.trials import count_trials

    m_dev, m_all = matches if matches is not None else (load_all(config, False), None)
    results: dict[str, Any] = {"periods": {}, "config_picks": copy.deepcopy(config["picks"]), "grillee": GRILLEE}
    for key, *_rest in PERIODS:
        burnt = _rest[1] == BURNT_SEASONS
        if burnt and m_all is None:
            m_all = load_all(config, True)
        r = run_period(key, m_all if burnt else m_dev, probs, config, n_boot)
        results["periods"][key] = r
    if with_abs:
        results["periods"]["abs_2425"] = run_abs(m_dev, probs, config, n_boot)
    if journal:  # consigné une fois tout calculé (pas de ligne orpheline si un calcul échoue)
        for r in results["periods"].values():
            if r["tested"]:
                journal_trial(r, config)
    results["n_holm"] = apply_holm(results)
    results["n_significant"] = int(sum(v["metrics"].get("p_holm", 1.0) < 0.05 for r in results["periods"].values() if r["tested"]
                                       for v in r["variants"].values() if v["model"] != "v1_blend" and not v["metrics"].get("holm_duplicate_of")))
    results["n_trials"] = count_trials()
    results["n_trials_selection"] = count_trials(["dc_grille", "variante", "ablation", "ablation_couverte"])
    results["n_trials_v2_backtest"] = count_trials(["backtest_v2", "holdout"], version="v2")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest v2 foot-picks (aucun pari n'est placé).")
    ap.add_argument("stage", choices=["probs", "run", "diag", "report", "all"])
    ap.add_argument("--n-boot", type=int, default=metrics.N_BOOT)
    ap.add_argument("--no-journal", action="store_true", help="ne pas consigner dans docs/essais (tests seulement)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = load_config()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.stage in ("probs", "run", "all"):
        probs = compute_probs(config)
        probs.to_pickle(OUT_DIR / "probs_merged.pkl")
    if a.stage in ("run", "all"):
        res = run_all(config, probs, n_boot=a.n_boot, journal=not a.no_journal)
        add_diagnostics(res, config)
        with open(OUT_DIR / "results_v2.pkl", "wb") as f:
            pickle.dump(res, f)
    if a.stage == "diag":
        with open(OUT_DIR / "results_v2.pkl", "rb") as f:
            res = pickle.load(f)
        add_diagnostics(res, config)
        with open(OUT_DIR / "results_v2.pkl", "wb") as f:
            pickle.dump(res, f)
    if a.stage in ("run", "diag", "all"):
        txt = summary_text(res)  # après les diagnostics (IC de CLV, filtre seul)
        (OUT_DIR / "summary_v2.txt").write_text(txt + "\n", encoding="utf-8")
        print(txt)
    if a.stage in ("report", "run", "diag", "all"):
        from footpicks.backtest import report_v2

        with open(OUT_DIR / "results_v2.pkl", "rb") as f:
            res = pickle.load(f)
        report_v2.build_report(res, REPORT_HTML, config)
    return 0



# --------------------------------------------------------------------------- diagnostic CLV (sans nouvelle variante)
def clv_ci(bets: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """IC95 de la CLV moyenne par bootstrap des relevés (colonne ``date`` = relevé)."""
    b = bets[np.isfinite(bets["clv"].astype(float))] if len(bets) else bets
    if len(b) < 2:
        return float("nan"), float("nan")
    g = b.groupby("date")["clv"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    means = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def filter_only_clv(m: pd.DataFrame, config: dict[str, Any], source: str = "b365") -> dict[str, float]:
    """Référence SANS modèle : CLV moyenne de toutes les sélections Bet365 (cote ≥ 1,50) qui passent le
    filtre CLV, et de toutes les sélections Bet365. Sert à séparer ce qui vient du filtre (Bet365 plus
    généreux que la moyenne du marché) de ce qui viendrait du modèle.

    Clés principales (``clv_filter``, ``clv_all``, ``n_filter``) : méthode de mesure (power) pour le
    filtre ET la clôture. Sensibilité : ``*_prop`` = filtre et clôture proportionnels (chiffres du
    rapport d'avant l'audit, +0,4 % en pseudo-test) ; ``clv_filter_propfilter_power`` = sélections du
    filtre proportionnel mesurées en power (calcul de l'auditeur, objection 15)."""
    fr_margin = float(config["backtest"]["fr_margin"])
    x = pd.DataFrame(1 / 3, index=m["match_id"], columns=[f"x_{c}" for c in ("p_h", "p_d", "p_a", "p_o25", "p_u25")])
    tabs = {}
    for meth, suf in ((metrics.devig_method(config), ""), (metrics.SENSITIVITY_DEVIG, "_prop")):
        cands, settle = engine.build_candidates(m, x, "x_", source, fr_margin, meth)
        c = cands.merge(settle, on=["match_id", "selection"])
        tabs[suf] = c[c["odds"] >= float(config["picks"]["min_odds"])].reset_index(drop=True)
    out: dict[str, float] = {}
    for suf, c in tabs.items():
        clv = np.log(c["odds"] / c["fair_close"])
        ok = engine.clv_mask(c, config)
        out.update({f"n_all{suf}": int(np.isfinite(clv).sum()), f"clv_all{suf}": float(np.nanmean(clv)), f"n_filter{suf}": int(ok.sum()),
                    f"clv_filter{suf}": float(np.nanmean(clv[ok])) if ok.any() else float("nan"),
                    f"mean_odds_filter{suf}": float(c.loc[ok, "odds"].mean()) if ok.any() else float("nan")})
    pw, pr = tabs[""], tabs["_prop"]
    assert (pw["match_id"].to_numpy() == pr["match_id"].to_numpy()).all() and (pw["selection"].to_numpy() == pr["selection"].to_numpy()).all()
    okp = engine.clv_mask(pr, config)  # sélections du filtre proportionnel, mesurées en power
    clv_pw = np.log(pw["odds"] / pw["fair_close"])
    out["clv_filter_propfilter_power"] = float(np.nanmean(clv_pw[okp])) if okp.any() else float("nan")
    return out


OLD_PROP_RESULTS = OUT_DIR / "results_v2_proportionnel_avant_audit.pkl"


def remeasure_clv(bets: pd.DataFrame, m: pd.DataFrame, method: str) -> np.ndarray:
    """CLV des paris SIMPLES ``bets`` (libellés « match_id:sélection@cote ») recalculée avec la clôture
    dévigorée par ``method``. Sert à remesurer les paris du rapport d'avant l'audit (filtre proportionnel)."""
    if bets is None or not len(bets):
        return np.array([])
    mi = m.set_index("match_id")
    fair, _ = engine.closing_fair_odds(mi, method)
    row = {k: i for i, k in enumerate(mi.index)}
    col = {s: j for j, s in enumerate(engine.SELECTIONS)}
    out = []
    for lab, odds in zip(bets["label"], bets["odds"]):
        if " + " in lab:
            out.append(np.nan)
            continue
        mid, sel = lab.split("@")[0].rsplit(":", 1)
        out.append(float(np.log(float(odds) / fair[row[mid], col[sel]])) if mid in row else np.nan)
    return np.asarray(out, dtype=float)


def before_audit_table(m_dev: pd.DataFrame, m_all: pd.DataFrame | None, config: dict[str, Any]) -> dict[str, Any]:
    """Sensibilité : paris du backtest v2 d'AVANT l'audit (filtre et CLV proportionnels, fichier
    ``results_v2_proportionnel_avant_audit.pkl``) remesurés avec la clôture « power ». Ce sont les chiffres
    de l'objection 15 (ex. mélange v2 pseudo-test −1,0 % -> −6,0 %). Aucune simulation refaite."""
    if not OLD_PROP_RESULTS.exists():
        return {}
    with open(OLD_PROP_RESULTS, "rb") as f:
        old = pickle.load(f)
    meth = metrics.devig_method(config)
    out: dict[str, Any] = {}
    for pk in ("validation", "pseudo", "2526"):
        r = old["periods"][pk]
        mm = m_all if pk == "2526" else m_dev
        mm = mm[mm["match_id"].isin(r["match_ids"])]
        for vk, v in r["variants"].items():
            if v["combos"]:
                continue
            b = v["bets"]
            cp = remeasure_clv(b, mm, meth)
            out[f"{pk}::{vk}"] = {"n": int(len(b)), "won": int(b["won"].sum()) if len(b) else 0,
                                  "mean_odds": float(b["odds"].mean()) if len(b) else float("nan"),
                                  "clv_prop": float(b["clv"].mean()) if len(b) else float("nan"),
                                  "clv_power": float(np.nanmean(cp)) if len(cp) else float("nan"),
                                  "clv_prop_lo": v["metrics"].get("clv_lo", float("nan")), "clv_prop_hi": v["metrics"].get("clv_hi", float("nan")),
                                  "roi": v["metrics"]["roi"]}
    return out


def add_diagnostics(results: dict[str, Any], config: dict[str, Any]) -> None:
    """Ajoute IC95 de la CLV moyenne (variantes existantes) et la référence « filtre seul ». Aucune variante nouvelle."""
    m_dev, m_all = load_all(config, False), None
    for key, r in results["periods"].items():
        for v in r["variants"].values():
            v["metrics"]["clv_lo"], v["metrics"]["clv_hi"] = clv_ci(v["bets"])
            if "clv_prop" in v["bets"].columns:
                v["metrics"]["clv_prop_lo"], v["metrics"]["clv_prop_hi"] = clv_ci(v["bets"].assign(clv=v["bets"]["clv_prop"]))
        if key == "abs_2425":
            continue
        _, _, seasons, _lo, _hi, _, _ = next(p for p in PERIODS if p[0] == key)
        if seasons == BURNT_SEASONS and m_all is None:
            m_all = load_all(config, True)
        mm = (m_all if seasons == BURNT_SEASONS else m_dev)
        mm = mm[mm["match_id"].isin(r["match_ids"])]
        r["filter_only"] = filter_only_clv(mm, config)
    if m_all is None:
        m_all = load_all(config, True)
    results["avant_audit"] = before_audit_table(m_dev, m_all, config)
    results["diagnostics"] = True
    results["devig_method"] = metrics.devig_method(config)


if __name__ == "__main__":
    raise SystemExit(main())
