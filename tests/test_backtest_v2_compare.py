"""Backtest v2 : comparaison v1 / v2 sur les MÊMES match_id, étiquette « GRILLÉE » pour 2526, Holm sur les
variantes v2, résumé < 30 lignes et rapport HTML (données synthétiques, aucune lecture de la base)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import pytest

from footpicks.backtest import report_v2, v2
from footpicks.config import load_config
from tests.test_backtest import synth_matches, synth_probs

CFG = load_config()


def _matches() -> pd.DataFrame:
    parts = [synth_matches(30, 4, seed=i, season=s, start=d) for i, (s, d) in
             enumerate([("2223", "2022-08-06"), ("2324", "2023-08-12"), ("2425", "2024-08-10"), ("2526", "2025-08-09")])]
    parts[-1] = synth_matches(60, 4, seed=9, season="2526", start="2025-08-09")  # jusqu'en février 2026
    m = pd.concat(parts, ignore_index=True)
    m.loc[m["date"] >= "2026-01-15", [c for c in m.columns if c.startswith(("ps_", "psc_", "pc_")) or c in ("p_o25", "p_u25")]] = np.nan
    return m


def _versions(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = m.copy()
    for c, a in (("ps_h", "avg_h"), ("ps_d", "avg_d"), ("ps_a", "avg_a"), ("p_o25", "avg_o25"), ("p_u25", "avg_u25")):
        q[c] = q[c].fillna(q[a])
    p1 = synth_probs(q, seed=1)
    base = synth_probs(q, seed=2)
    nom = synth_probs(q, seed=3, noise=0.5).filter(like="blend_").rename(columns=lambda c: c.replace("blend_", "nomkt_"))
    p2 = pd.concat([base, nom], axis=1)
    p2 = p2.drop(index=p2.index[:3])  # une version sans proba pour 3 matchs : ils doivent sortir des DEUX
    return p1, p2


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict:
    import os

    os.environ["FOOTPICKS_TRIALS_PATH"] = str(tmp_path_factory.mktemp("t") / "essais.jsonl")
    try:
        m = _matches()
        p1, p2 = _versions(m)
        probs = v2.merge_versions(p1, p2)
        assert len(probs) == len(m) - 3
        dev = m[m["season"] != "2526"]
        return v2.run_all(CFG, probs, n_boot=200, journal=True, matches=(dev, m), with_abs=False)
    finally:
        os.environ.pop("FOOTPICKS_TRIALS_PATH", None)


def test_v1_and_v2_compared_on_same_match_ids(results: dict) -> None:
    m = _matches()
    dropped = set(m["match_id"].iloc[:3])
    for key, r in results["periods"].items():
        ids = set(r["match_ids"])
        assert ids and not ids & dropped, key
        models = {v["model"] for v in r["variants"].values()}
        assert models == {"v1_blend", "v2_blend", "v2_nomkt"}
        for v in r["variants"].values():
            assert set(v["match_ids"]) == ids  # même univers de matchs pour chaque modèle / source
            if len(v["bets"]):
                bet_ids = {lab.split(":")[0] for x in v["bets"]["label"] for lab in x.split(" + ")}
                assert bet_ids <= ids
        # même nombre de matchs pariables v1 et v2 (mêmes cotes, mêmes matchs)
        for s in v2.SOURCES:
            n = {r["variants"][v2.vname(mo, s, False)]["metrics"]["n_bettable_matches"] for mo in ("v1_blend", "v2_blend", "v2_nomkt")}
            assert len(n) == 1, (key, s, n)
        pr = r["prob"]
        assert pr.groupby("market")["n"].nunique().eq(1).all()  # log loss sur l'échantillon commun


def test_burnt_label_on_2526(results: dict) -> None:
    for key in ("2526", "2526_ad", "2526_jm"):
        assert results["periods"][key]["tag"] == v2.GRILLEE
        assert "déjà ouverte en v1, n'est plus un test indépendant" in v2.GRILLEE
    for key in ("validation", "pseudo"):
        assert "GRILL" not in results["periods"][key]["tag"]
    assert {d for d in results["periods"]["2526_jm"]["match_ids"]} and all(i.split("_")[1] >= "2026-01-01" for i in results["periods"]["2526_jm"]["match_ids"])
    assert all(i.split("_")[1] < "2026-01-01" for i in results["periods"]["2526_ad"]["match_ids"])


def test_rules_are_config_rules(results: dict) -> None:
    assert results["config_picks"]["combos"]["enabled"] is False  # défaut inchangé
    for r in results["periods"].values():
        for v in r["variants"].values():
            b = v["bets"]
            if len(b):
                assert (b["odds"] >= 1.5).all() and (b["stake"] <= 2.0 + 1e-9).all()
                assert b.groupby("date").size().max() <= 2 and b.groupby("date")["stake"].sum().max() <= 4.0 + 1e-9
                if not v["combos"]:
                    assert (b["kind"] == "simple").all()


def test_holm_on_v2_variants_only(results: dict) -> None:
    n = sum(1 for r in results["periods"].values() if r["tested"] for v in r["variants"].values() if v["model"] != "v1_blend")
    assert results["n_holm_raw"] == n == 3 * 2 * 3 * 2  # 3 périodes testées × 2 modèles v2 × 3 sources × combinés oui/non
    # objection 24 : doublons (même suite de paris dans la même période) retirés avant Holm
    sigs = {(pk, v2.bets_signature(v["bets"])) for pk, r in results["periods"].items() if r["tested"]
            for v in r["variants"].values() if v["model"] != "v1_blend"}
    assert results["n_holm"] == len(sigs) < n
    for pk, r in results["periods"].items():
        for v in r["variants"].values():
            if r["tested"] and v["model"] != "v1_blend":
                mt = v["metrics"]
                assert mt["p_holm"] >= mt["p_value"] - 1e-12
                if mt.get("holm_duplicate_of"):
                    rp, rv = mt["holm_duplicate_of"].split("::")
                    rep = results["periods"][rp]["variants"][rv]
                    assert mt["p_holm"] == rep["metrics"]["p_holm"] and v2.bets_signature(v["bets"]) == v2.bets_signature(rep["bets"])
    assert results["n_trials_v2_backtest"] == 3  # un lancement journalisé par période testée


def test_summary_and_html(results: dict, tmp_path) -> None:
    txt = v2.summary_text(results)
    assert len(txt.splitlines()) < 30 and "ARGENT RÉEL : NON" in txt and "GRILLÉE" in txt
    out = report_v2.build_report(results, tmp_path / "r.html", CFG)
    h = out.read_text(encoding="utf-8")
    assert "ARGENT RÉEL : NON" in h and html.escape(v2.GRILLEE) in h and "prefers-color-scheme: dark" in h and "viewport" in h
    assert "combinés activés" in h and "Limites" in h and "API-Football suspendu" in h
