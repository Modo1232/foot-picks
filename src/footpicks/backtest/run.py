"""CLI du backtest : ``python -m footpicks.backtest.run --phase validation`` puis ``--phase holdout``.

La phase holdout (saison 2526) ne tourne qu'UNE fois : chaque lancement est journalisé dans
``docs/rapports/holdout_run.log`` (horodatage, hash git, sha256 des sources) ; un 2e lancement est
refusé sauf ``--force`` (journalisé comme tel). Aucun paramètre n'est réglé ici : tout vient de
config.yaml et de models/params.yaml. L'outil ne place jamais de pari.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from footpicks.backtest import engine, metrics
from footpicks.config import ROOT, load_config

log = logging.getLogger("footpicks.backtest.run")

PRINCIPAL = "blend_|fr_sim|regles"
STAKINGS = ("regles", "plat")
HOLDOUT_LOG = ROOT / "docs" / "rapports" / "holdout_run.log"
OUT_DIR = ROOT / "data" / "backtest"
REPORT_HTML = ROOT / "docs" / "backtest_v1.html"
RANDOM_BETTOR_ROI = -0.061  # ≈ 1/1.065 − 1 : parieur aléatoire face à 6,5 % de marge


def variant_list(phase: str) -> list[tuple[str, str, str]]:
    """Variantes PRÉ-ENREGISTRÉES : modèle × source de cotes × mises (+ repli moyenne en holdout)."""
    sources = ["fr_sim", "b365"] + (["fr_avg"] if phase == "holdout" else [])
    return [(m, s, k) for s in sources for m in engine.MODEL_PREFIXES for k in STAKINGS]


def vname(model: str, source: str, staking: str) -> str:
    return f"{model}|{source}|{staking}"


# --------------------------------------------------------------------------- données
def phase_seasons(phase: str, config: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(saisons évaluées, saisons chargées). En validation, 2526 n'est jamais chargée."""
    s = config["seasons"]
    hist = list(s["warmup"]) + list(s["tuning"]) + list(s["validation"])
    if phase == "validation":
        return list(s["validation"]), hist
    if phase == "holdout":
        return list(s["holdout"]), hist + list(s["holdout"])
    raise ValueError(phase)


def load_phase(phase: str, config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    from footpicks.data import load_matches

    target, loaded = phase_seasons(phase, config)
    m = load_matches(ROOT / config["paths"]["db"], leagues=config["leagues"], seasons=loaded)
    m["season"] = m["season"].astype(str)
    if phase == "validation":
        assert not set(m["season"]) & set(config["seasons"]["holdout"]), "holdout chargé en validation"
    return m, target


# --------------------------------------------------------------------------- exécution
def run_phase(
    phase: str, matches: pd.DataFrame, probs: pd.DataFrame, config: dict[str, Any], seasons: list[str], n_boot: int = metrics.N_BOOT
) -> dict[str, Any]:
    """Toutes les variantes + métriques de probas pour une phase. Pur calcul (pas d'E/S)."""
    m = matches[matches["season"].astype(str).isin(seasons)].copy()
    probs = probs.reindex(m["match_id"]).dropna(how="all")
    m = m[m["match_id"].isin(probs.index)]
    fr_margin = float(config["backtest"]["fr_margin"])
    init = float(config["bankroll"]["initial"])
    res: dict[str, Any] = {"phase": phase, "seasons": seasons, "n_matches": int(len(m)), "variants": {}, "created": _now()}
    res["coverage"] = {
        "pinnacle_open_1x2": int(m[["ps_h", "ps_d", "ps_a"]].notna().all(axis=1).sum()),
        "pinnacle_close_1x2": int(m[["psc_h", "psc_d", "psc_a"]].notna().all(axis=1).sum()),
        "pinnacle_open_ou": int(m[["p_o25", "p_u25"]].notna().all(axis=1).sum()),
        "b365_1x2": int(m[["b365_h", "b365_d", "b365_a"]].notna().all(axis=1).sum()),
    }
    res["prob_metrics"] = metrics.prob_metrics(m, probs, engine.MODEL_PREFIXES)
    res["calibration"] = metrics.calibration(m, probs, ("blend_", "pin_open_", "pin_close_"))
    for model, source, staking in variant_list(phase):
        name = vname(model, source, staking)
        cands, settle = engine.build_candidates(m, probs, model, source, fr_margin)
        if staking == "regles":
            bets, journal, equity = engine.simulate_rules(cands, settle, config)
        else:
            bets, equity = engine.simulate_flat(cands, settle, config)
            journal = None
        met = metrics.bet_metrics(bets, equity, init, n_boot=n_boot)
        met["n_bettable_matches"] = int(cands["match_id"].nunique())
        met["n_candidates_pos"] = int(((cands["p_model"] * cands["odds"] - 1) > float(config["picks"]["min_edge"])).sum())
        res["variants"][name] = {
            "model": model, "source": source, "staking": staking, "metrics": met, "bets": bets, "equity": equity,
            "journal": journal if name == PRINCIPAL or staking == "regles" else None,
            "by_league": metrics.breakdown(bets, "league"), "by_market": metrics.breakdown(bets, "market"),
            "by_kind": metrics.breakdown(bets, "kind"), "monthly": metrics.monthly(bets),
        }
        log.info("%s %s : %d paris, ROI %s", phase, name, met["n"], f"{met['roi']:.3f}" if met["n"] else "—")
    if phase == "holdout":
        res["periods"] = period_metrics(m, probs, res["variants"], init, n_boot)
    adj = metrics.holm({k: v["metrics"]["p_value"] for k, v in res["variants"].items()})
    for k, v in res["variants"].items():
        v["metrics"]["p_holm"] = adj[k]
    res["n_variants"] = len(res["variants"])
    return res


HOLDOUT_PERIODS = (("août-déc 2025 (Pinnacle présent)", None, "2026-01-01"), ("janv-mai 2026 (Pinnacle absent)", "2026-01-01", None))


def period_metrics(m: pd.DataFrame, probs: pd.DataFrame, variants: dict[str, Any], init: float, n_boot: int) -> dict[str, Any]:
    """Holdout découpé en deux périodes (consigne chef de projet) : métriques de probas et de
    paris recalculées sur les paris de chaque période (la bankroll reste celle du chemin complet)."""
    out: dict[str, Any] = {}
    for label, lo, hi in HOLDOUT_PERIODS:
        d = m["date"].astype(str)
        sel = pd.Series(True, index=m.index)
        if lo:
            sel &= d >= lo
        if hi:
            sel &= d < hi
        mm = m[sel]
        per: dict[str, Any] = {"n_matches": int(len(mm)), "pinnacle_open_1x2": int(mm[["ps_h", "ps_d", "ps_a"]].notna().all(axis=1).sum()), "variants": {}}
        per["prob_metrics"] = metrics.prob_metrics(mm, probs.reindex(mm["match_id"]), engine.MODEL_PREFIXES) if len(mm) else pd.DataFrame()
        for k, v in variants.items():
            b, eq = v["bets"], v["equity"]
            if len(b):
                bd = b["date"].astype(str)
                b = b[((bd >= lo) if lo else True) & ((bd < hi) if hi else True)]
            if eq is not None and len(eq):
                ed = eq["date"].astype(str)
                eq = eq[((ed >= lo) if lo else True) & ((ed < hi) if hi else True)]
            start = float(eq["bankroll"].iloc[0] - (b[b["date"] == eq["date"].iloc[0]]["profit"].sum() if len(b) else 0)) if eq is not None and len(eq) else init
            per["variants"][k] = metrics.bet_metrics(b, eq if eq is not None else pd.DataFrame(), start, n_boot=n_boot)
        out[label] = per
    return out


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _pct(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f} %"


def summary_text(res: dict[str, Any]) -> str:
    """Résumé texte (< 30 lignes) d'une phase."""
    tag = " [OPTIMISTE : données ayant servi aux choix]" if res["phase"] == "validation" else " [RÉSULTAT PRINCIPAL]"
    L = [f"=== foot-picks BACKTEST — phase {res['phase']}{tag} ({'/'.join(res['seasons'])}, {res['n_matches']} matchs) — aucun pari placé ==="]
    pm = res["prob_metrics"]
    pm = pm[pm["sample"] == "commun"]
    for mk, lab in (("1x2", "1X2"), ("ou25", "O/U"), ("btts", "BTTS")):
        sub = pm[pm["market"] == mk]
        if sub.empty:
            continue
        L.append(f"Log loss {lab} (n={sub['n'].iloc[0]}) : " + ", ".join(f"{r.source} {r.logloss:.4f}" for r in sub.itertuples()))
    p = res["variants"][PRINCIPAL]["metrics"]
    L.append(f"PRINCIPALE (mélange + cotes FR simulées + règles) : {p['n']} propositions ({p['n_simple']} simples, {p['n_combine']} combinés) sur {p['n_days']} jours")
    if p["n"]:
        L.append(f"  ROI {_pct(p['roi'])} [IC95 {_pct(p['ci_lo'])} ; {_pct(p['ci_hi'])}], p={p['p_value']:.3f} (Holm {p['p_holm']:.3f}), réussite {100*p['hit']:.1f} %, cote moy. {p['mean_odds']:.2f}")
        L.append(f"  bankroll 100 € -> {p['final_bankroll']:.2f} €, drawdown max {p['dd_eur']:.2f} €, CLV moy. {_pct(p['clv_mean'], 2)} ({100*p['clv_pos']:.0f} % > 0)")
    f = res["variants"]["blend_|fr_sim|plat"]["metrics"]
    if f["n"]:
        L.append(f"À plat (mélange, FR simulée) : {f['n']} paris, ROI {_pct(f['roi'])} [IC95 {_pct(f['ci_lo'])} ; {_pct(f['ci_hi'])}], CLV {_pct(f['clv_mean'], 2)}")
    else:
        L.append("À plat (mélange, FR simulée) : 0 pari")
    L.append(f"Toutes les variantes ({res['n_variants']} ; p unilatérale bootstrap brute/Holm) :")
    items = [f"{k:<22} n={v['metrics']['n']:>5} ROI {_pct(v['metrics']['roi']):>8} p={v['metrics']['p_value']:.2f}/{v['metrics']['p_holm']:.2f}"
             for k, v in res["variants"].items()]
    for i in range(0, len(items), 2):
        L.append("  " + " | ".join(items[i:i + 2]))
    sig = [k for k, v in res["variants"].items() if v["metrics"]["p_holm"] < 0.05]
    L.append(f"Repère : parieur aléatoire à 6,5 % de marge ≈ {100*RANDOM_BETTOR_ROI:.0f} %. Variantes significatives après Holm : {len(sig)}")
    for lab, per in res.get("periods", {}).items():
        pp = per["variants"][PRINCIPAL]
        fa = per["variants"].get("blend_|fr_avg|regles", {})
        L.append(f"  {lab} : principale n={pp['n']} ROI {_pct(pp['roi'])} CLV {_pct(pp['clv_mean'], 2)} ; repli moyenne n={fa.get('n', 0)} ROI {_pct(fa.get('roi', float('nan')))}")
    L.append("ARGENT RÉEL : NON (go/no-go = ≥150 propositions EN DIRECT, CLV moy. > +1 %, borne basse IC95 ROI > 0)")
    assert len(L) < 30, "résumé trop long"
    return "\n".join(L)


# --------------------------------------------------------------------------- journal holdout
def source_hashes() -> dict[str, str]:
    files = sorted((ROOT / "src").rglob("*")) + [ROOT / "config.yaml"]
    out = {}
    for f in files:
        if not f.is_file() or "__pycache__" in f.parts or f.suffix not in {".py", ".yaml", ".csv"}:
            continue
        out[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def git_hash() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
            return r.stdout.strip() + (" (+ modifications non commitées)" if dirty else "")
        return f"non disponible ({r.stderr.strip() or 'pas de dépôt git'})"
    except Exception as e:  # noqa: BLE001
        return f"non disponible ({e})"


def holdout_already_run(log_path: Path = HOLDOUT_LOG) -> int:
    if not log_path.exists():
        return 0
    return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.startswith("LANCEMENT"))


def write_holdout_log(event: str, lines: list[str], log_path: Path = HOLDOUT_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{event} {_now()}\n")
        for line in lines:
            f.write(f"  {line}\n")


def _holdout_header(force: bool, previous: int) -> list[str]:
    h = source_hashes()
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(h.items())).encode()).hexdigest()
    lines = [f"git : {git_hash()}", f"sha256 combiné des sources : {combined}", f"forcé : {'OUI (--force), lancements précédents : ' + str(previous) if force else 'non'}",
             f"commande : {' '.join(sys.argv)}"]
    lines += [f"sha256 {v}  {k}" for k, v in sorted(h.items())]
    return lines


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None, predict: Callable[..., pd.DataFrame] | None = None,
         matches: pd.DataFrame | None = None, out_dir: Path = OUT_DIR, log_path: Path = HOLDOUT_LOG,
         report_path: Path | None = REPORT_HTML, config: dict[str, Any] | None = None, n_boot: int = metrics.N_BOOT) -> int:
    ap = argparse.ArgumentParser(description="Backtest foot-picks (aucun pari n'est placé).")
    ap.add_argument("--phase", choices=["validation", "holdout"], required=True)
    ap.add_argument("--force", action="store_true", help="relancer le holdout (journalisé)")
    ap.add_argument("--no-cache", action="store_true", help="recalculer les probas de validation")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = config or load_config()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "holdout":
        prev = holdout_already_run(log_path)
        if prev and not args.force:
            write_holdout_log("REFUS", [f"lancement refusé : holdout déjà lancé {prev} fois (utiliser --force)"], log_path)
            print(f"REFUS : la phase holdout a déjà été lancée ({prev} fois, voir {log_path}). --force pour relancer (journalisé).")
            return 2
        write_holdout_log("LANCEMENT", _holdout_header(args.force, prev), log_path)

    if matches is None:
        matches, seasons = load_phase(args.phase, config)
    else:
        seasons = phase_seasons(args.phase, config)[0]
    if predict is None:
        from footpicks.models import predict_walk_forward as predict
    cache = out_dir / f"probs_{args.phase}.pkl"
    if args.phase == "validation" and cache.exists() and not args.no_cache:
        probs = pd.read_pickle(cache)
        log.info("probas de validation lues dans %s", cache)
    else:
        probs = predict(matches, seasons)
        probs.to_pickle(cache)
    res = run_phase(args.phase, matches, probs, config, seasons, n_boot=n_boot)
    with open(out_dir / f"results_{args.phase}.pkl", "wb") as f:
        pickle.dump(res, f)
    txt = summary_text(res)
    (out_dir / f"summary_{args.phase}.txt").write_text(txt + "\n", encoding="utf-8")
    if args.phase == "holdout":
        write_holdout_log("FIN", ["résultats : " + str(out_dir / "results_holdout.pkl")] + txt.splitlines(), log_path)
    if report_path is not None:
        from footpicks.backtest import report

        report.build_report(out_dir, report_path, config)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
